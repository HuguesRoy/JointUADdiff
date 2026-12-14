"""Configurable training loop with callback integration.

This module implements a flexible and lightweight `Trainer` class designed
for research workflows. It handles the full training and validation process,
integrates seamlessly with callbacks, EMA (exponential moving average),
learning rate schedulers, and gradient clipping, and logs progress using
Hydra’s centralized logging system.

The design emphasizes:
    • Simplicity — minimal boilerplate while remaining extensible.
    • Transparency — callbacks receive lifecycle events at key stages.
    • Flexibility — supports gradient accumulation, checkpoint resume,
      and multiple model architectures.

Typical usage example
---------------------
>>> trainer = Trainer(
...     model=model,
...     optimizer=optimizer,
...     train_config=cfg.trainer.train_config,
...     data_wrapper=wrapper,
...     output_dir=cfg.trainer.output_dir,
...     scheduler=scheduler,
...     ema=ema,
...     callbacks=callbacks,
... )
>>> trainer.train(train_loader, validation_loader)

The model must implement at least one of the following:
    • `train_step(batch_dict)` -> returns a scalar loss or a dict containing "loss"
    • (optional) `loss(pred, target)` if additional flexibility is desired

Callbacks can extend training behavior by overriding any of the following hooks:
    - on_train_begin(self, trainer)
    - on_epoch_begin(self, trainer)
    - on_batch_end(self, trainer)
    - on_validation_end(self, trainer)
    - on_epoch_end(self, trainer)
    - on_train_end(self, trainer)
    - (optional) resume(self, trainer)

All logging goes through the standard `logging` module, which Hydra automatically
redirects into timestamped log directories (e.g. `outputs/YYYY-MM-DD/HH-MM-SS/`).
"""

import os
import torch
import logging
from torch.utils.data import DataLoader
from typing import Optional, List
from tqdm import tqdm
from torch.amp import autocast, GradScaler
from contextlib import nullcontext 
from utils import EMAHelper
from utils.ddp import is_ddp_model, is_distributed, is_main_process, reduce_mean, unwrap_model
from interfaces.outputs import normalize_step_output
log = logging.getLogger(__name__)




class Trainer:
    """Encapsulates a complete training and validation loop with callback hooks.

    The `Trainer` class coordinates the iterative training process over epochs,
    handling forward/backward passes, optimizer steps, learning rate scheduling,
    EMA updates, and validation evaluation. It also provides lifecycle signals
    to callback objects, enabling modular logging, checkpointing, and monitoring.

    Parameters
    ----------
    model : torch.nn.Module
        The model to be trained. Must implement a `train_step(batch_dict)` method
        that returns a loss tensor or a dictionary containing the key `"loss"`.

    optimizer : torch.optim.Optimizer
        Optimizer instance responsible for model parameter updates.

    train_config : omegaconf.DictConfig or similar
        Training configuration with at least the following attributes:
            - `n_epoch`: number of epochs to train
            - `device`: computation device (e.g. "cuda" or "cpu")
            - `clip_grad_norm`: optional gradient clipping threshold
            - `eval_patience`: evaluation frequency in epochs
            - `start_epoch`: epoch to start from (for resume)
            - (optional) `accumulate_grad_batches`: steps to accumulate gradients

    data_wrapper : callable
        Function that transforms a raw batch from the DataLoader into the
        ordered dictionary expected by the model (e.g. `{"x": ..., "y": ...}`).

    output_dir : str
        Base directory where logs, checkpoints, and results are stored.

    scheduler : torch.optim.lr_scheduler._LRScheduler, optional
        Learning rate scheduler, stepped at the end of each epoch.

    ema : torch.nn.Module, optional
        Exponential moving average tracker with `register()` and `update()` methods.

    callbacks : list of Callback, optional
        List of callback instances. Each will be notified at defined training events.

    Notes
    -----
    - All logging is handled via Hydra's logger (`logging.getLogger(__name__)`).
    - Checkpointing and resuming are typically managed via `CheckpointCallback`.
    - Gradient clipping, accumulation, and EMA updates are applied automatically.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_config,
        data_wrapper,
        output_dir: str,
        device: str | torch.device | None = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        ema: Optional[torch.nn.Module] = None,
        callbacks: Optional[List] = None,
    ):
        """Initialize trainer state and runtime configuration."""
        self._init_config(train_config, device=device)

        self.model = model if is_ddp_model(model) else model.to(self.device)
        self.model_without_ddp = unwrap_model(self.model)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.ema = ema
        self.output_dir = output_dir
        self.is_distributed = is_distributed()
        self.is_main_process = is_main_process()

        self.data_wrapper = data_wrapper
        self.callbacks = callbacks if callbacks is not None else []

        self._stop_training = False

        self.autocast_device_type = torch.device(self.device).type
        self.scaler = GradScaler(self.autocast_device_type, enabled=self.use_amp)
        

    def _init_config(self, train_config, device=None):
        """Extract relevant attributes from the Hydra configuration object."""
        self.n_epoch = train_config.n_epoch
        self.device = str(device or getattr(train_config, "device", "cuda"))
        self.clip_grad_norm = train_config.clip_grad_norm
        self.eval_patience = train_config.eval_patience
        self.current_epoch = train_config.start_epoch
        self.accumulate_grad_batches = getattr(
            train_config, "accumulate_grad_batches", 1
        )
        if self.accumulate_grad_batches < 1:
            raise ValueError("accumulate_grad_batches must be positive")
        self.use_amp = train_config.use_amp
        self.use_tqdm = train_config.use_tqdm

    def _progress(self, iterable, **kwargs):
        """Conditional tqdm wrapper."""
        if self.use_tqdm and self.is_main_process:
            return tqdm(iterable, **kwargs)
        else:
            return iterable

    def _call_callbacks(self, hook_name: str):
        if not self.is_main_process:
            return
        for cb in self.callbacks:
            getattr(cb, hook_name)(self)

    def train(self, train_loader: DataLoader, validation_loader: Optional[DataLoader] = None):
        """Execute the main training loop.

        This function orchestrates the full training and validation process,
        including optimizer updates, EMA, learning rate scheduling, and callback
        notifications. EMA advances only when AMP accepts the optimizer step.
        Gradients are averaged over the actual number of batches in each group,
        including the final partial group.

        Parameters
        ----------
        train_loader : torch.utils.data.DataLoader
            DataLoader yielding training batches.

        validation_loader : torch.utils.data.DataLoader, optional
            DataLoader yielding validation batches for periodic evaluation.
        """
        if self.ema is not None:
            self.ema.register(self.model_without_ddp)
        self.model.train()

        # Allow callbacks to restore checkpointed state if applicable
        for cb in self.callbacks:
            if hasattr(cb, "resume"):
                cb.resume(self)

        self._call_callbacks("on_train_begin")

        for epoch in range(self.current_epoch, self.n_epoch):
            self.current_epoch = epoch
            self._stop_training = False
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            self._call_callbacks("on_epoch_begin")

            epoch_loss = 0.0
            valid_batches = 0
            accumulated_batches = 0
            self.model.train()

            self.optimizer.zero_grad(set_to_none=True)

            for batch_idx, batch in enumerate(
                self._progress(train_loader, desc=f"Epoch {epoch + 1}/{self.n_epoch}")
            ):

                self.current_batch = self.data_wrapper(batch)
                
                with autocast(device_type=self.autocast_device_type, enabled=self.use_amp):
                    if self.is_distributed:
                        loss_out = self.model(self.current_batch)
                    else:
                        loss_out = self.model_without_ddp.train_step(self.current_batch)
                    loss_out = normalize_step_output(
                        loss_out,
                        context=f"{self.model_without_ddp.__class__.__name__}.train_step",
                    )
                    loss = loss_out["loss"]

                if not torch.is_tensor(loss):
                    raise TypeError(f"loss must be a tensor, got {type(loss)}")

                if loss.ndim != 0:
                    raise ValueError("train_step must return a scalar loss")
                if not torch.isfinite(loss).item():
                    log.warning("Non-finite loss at epoch %s, batch %s", epoch, batch_idx)
                    self.optimizer.zero_grad(set_to_none=True)
                    accumulated_batches = 0
                    continue

                if not loss.requires_grad:
                    raise RuntimeError(
                        f"Detached loss at epoch {epoch}, batch {batch_idx}: "
                        f"loss={loss.item()}, grad_fn={loss.grad_fn}. "
                        f"Check train_step: avoid .item(), float(...), torch.tensor(loss), "
                        f"loss.detach(), or computing the loss under torch.no_grad()."
                    )
                self.loss_batch = {
                    "epoch": epoch,
                    "batch_idx": batch_idx,
                    "value": float(loss.item()),
                    "output": loss_out,
                }

                # Backward
                self.scaler.scale(loss).backward()
                accumulated_batches += 1

                is_last_batch = (batch_idx + 1) == len(train_loader)
                should_step = accumulated_batches == self.accumulate_grad_batches or is_last_batch

                if should_step:
                    self.scaler.unscale_(self.optimizer)
                    for param in self.model_without_ddp.parameters():
                        if param.grad is not None:
                            param.grad.div_(accumulated_batches)
                    if self.clip_grad_norm and self.clip_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model_without_ddp.parameters(), self.clip_grad_norm
                        )

                    scale_before = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

                    if self.ema is not None and self.scaler.get_scale() >= scale_before:
                        self.ema.update(self.model_without_ddp)
                    accumulated_batches = 0

                epoch_loss += loss.item()
                valid_batches += 1
                
                self._call_callbacks("on_batch_end")

            self.last_train_loss = epoch_loss / valid_batches if valid_batches else float("nan")
            self.last_train_loss = float(
                reduce_mean(
                    torch.tensor(self.last_train_loss, device=self.device)
                ).item()
            )
            log.info(f"[Trainer] Epoch {epoch}: train_loss={self.last_train_loss:.6f}")

            # Validation
            if epoch % self.eval_patience == 0 and validation_loader is not None:
                self.val_loss = self.eval(validation_loader)
            else:
                self.val_loss = None

            self._call_callbacks("on_validation_end")

            # Scheduler step
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    if self.val_loss is not None:
                        self.scheduler.step(self.val_loss)
                else:
                    self.scheduler.step()

            self._call_callbacks("on_epoch_end")

            if self._stop_training:
                log.info("[Trainer] Early stopping triggered.")
                break

        self._call_callbacks("on_train_end")


    def eval(self, validation_loader: DataLoader) -> float:
        """Evaluate model performance on a validation set.

        Parameters
        ----------
        validation_loader : torch.utils.data.DataLoader
            DataLoader yielding validation batches.

        Returns
        -------
        float
            Mean validation loss across all batches.
        """
        self.model.eval()
        total_loss = 0.0

        ema_ctx = EMAHelper(self.ema, self.model_without_ddp) if self.ema is not None else nullcontext()

        with ema_ctx:
            with torch.no_grad(), autocast(device_type=self.autocast_device_type, enabled=self.use_amp):
                for batch in self._progress(
                    validation_loader,
                    desc=f"Validation: Epoch {self.current_epoch + 1}/{self.n_epoch}",
                ):
                    dict_ord = self.data_wrapper(batch)
                    if hasattr(self.model_without_ddp, "validation_step"):
                        loss_out = self.model_without_ddp.validation_step(dict_ord)
                    elif self.is_distributed:
                        loss_out = self.model(dict_ord)
                    else:
                        loss_out = self.model_without_ddp.train_step(dict_ord)

                    loss_out = normalize_step_output(
                        loss_out,
                        context=f"{self.model_without_ddp.__class__.__name__}.validation_step",
                    )
                    loss = loss_out["loss"]
                    total_loss += loss.item()

        mean_loss = total_loss / len(validation_loader)
        mean_loss = float(
            reduce_mean(torch.tensor(mean_loss, device=self.device)).item()
        )
        log.info(f"[Trainer] Validation loss: {mean_loss:.6f}")

        self.model.train()
        return mean_loss
