"""
AdversarialTrainer: dual-optimizer training loop with optional discriminator warm-up.

This trainer supports adversarial models such as GANs or diffusion-discriminator
hybrids. It trains the generator alone for an initial warm-up period, then starts
joint generator/discriminator training.

Expected model API
------------------
The model should implement:

    train_step_generator(batch_dict, use_discriminator: bool = True) -> torch.Tensor

    train_step_discriminator(batch_dict) -> torch.Tensor

Optionally:

    eval_step(batch_dict) -> torch.Tensor

Typical schedule
----------------
If train_config.disc_start_epoch = 500:

    epochs 0--499: generator only
    epochs 500--end: generator + discriminator

Hydra config example
--------------------
trainer:
  train_config:
    n_epoch: 1000
    batch_size: 32
    device: cuda
    clip_grad_norm: 1.0
    eval_patience: 10
    start_epoch: 0
    accumulate_grad_batches: 1

    disc_start_epoch: 500
    disc_steps_per_gen: 1
    gen_steps_per_disc: 1
    ema_update_interval: 1
"""

import os
import torch
import logging
from contextlib import contextmanager

from torch.utils.data import DataLoader
from typing import Optional, List
from tqdm import tqdm
from utils.ddp import is_ddp_model, is_distributed, is_main_process, reduce_mean, unwrap_model
from interfaces.outputs import normalize_step_output


log = logging.getLogger(__name__)


@contextmanager
def _freeze_parameters(module):
    """Keep discriminator weights fixed while propagating generator gradients."""
    parameters = list(module.parameters())
    original = [parameter.requires_grad for parameter in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in zip(parameters, original):
            parameter.requires_grad_(requires_grad)


class AdversarialTrainer:
    """
    Complete training and validation loop for adversarial models.

    Parameters
    ----------
    model : torch.nn.Module
        Model containing at least:
            - model.generator
            - model.discriminator
            - train_step_generator(...)
            - train_step_discriminator(...)

    optim_g : torch.optim.Optimizer
        Optimizer for the generator.

    optim_d : torch.optim.Optimizer
        Optimizer for the discriminator.

    train_config : omegaconf.DictConfig
        Training configuration.

    data_wrapper : callable
        Function mapping raw dataloader batches to dictionaries.

    output_dir : str
        Directory for logs, checkpoints, and generated outputs.

    scheduler_g : torch.optim.lr_scheduler._LRScheduler, optional
        Learning-rate scheduler for the generator.

    scheduler_d : torch.optim.lr_scheduler._LRScheduler, optional
        Learning-rate scheduler for the discriminator.

    ema : object, optional
        EMA tracker for the generator. Expected API:
            - ema.register(module)
            - ema.update(module)

    callbacks : list, optional
        Callback objects with optional methods:
            - resume(self, trainer)
            - on_train_begin(self, trainer)
            - on_epoch_begin(self, trainer)
            - on_batch_end(self, trainer)
            - on_validation_end(self, trainer)
            - on_epoch_end(self, trainer)
            - on_train_end(self, trainer)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optim_g: torch.optim.Optimizer,
        optim_d: torch.optim.Optimizer,
        train_config,
        data_wrapper,
        output_dir: str,
        device: str | torch.device | None = None,
        scheduler_g: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        scheduler_d: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        ema: Optional[torch.nn.Module] = None,
        callbacks: Optional[List] = None,
    ):
        self._init_config(train_config, device=device)

        self.model = model if is_ddp_model(model) else model.to(self.device)
        self.model_without_ddp = unwrap_model(self.model)
        self.is_distributed = is_distributed()
        self.is_main_process = is_main_process()

        self.opt_gen = optim_g
        self.opt_disc = optim_d

        self.scheduler_g = scheduler_g
        self.scheduler_d = scheduler_d

        self.ema = ema
        self.output_dir = output_dir

        self.data_wrapper = data_wrapper
        self.callbacks = callbacks if callbacks is not None else []

        self._stop_training = False

        self.current_batch = None
        self.loss_batch = None
        self.val_loss = None

        self.last_train_loss_g = None
        self.last_train_loss_d = None
        self.gen_optimizer_steps = 0

    def _progress(self, iterable, **kwargs):
        if self.is_main_process:
            return tqdm(iterable, **kwargs)
        return iterable

    def _call_callbacks(self, hook_name: str):
        if not self.is_main_process:
            return
        for cb in self.callbacks:
            getattr(cb, hook_name)(self)

    # -------------------------------------------------------------------------
    # Config
    # -------------------------------------------------------------------------
    def _init_config(self, train_config, device=None):
        """
        Extract training parameters from Hydra config.
        """

        self.n_epoch = train_config.n_epoch
        self.batch_size = train_config.batch_size
        self.device = str(device or getattr(train_config, "device", "cuda"))
        self.clip_grad_norm = train_config.clip_grad_norm
        self.eval_patience = train_config.eval_patience
        self.current_epoch = train_config.start_epoch

        self.accumulate_grad_batches = getattr(
            train_config,
            "accumulate_grad_batches",
            1,
        )
        if self.accumulate_grad_batches < 1:
            raise ValueError("accumulate_grad_batches must be positive")

        # Adversarial schedule
        self.disc_start_epoch = getattr(
            train_config,
            "disc_start_epoch",
            500,
        )

        self.disc_steps_per_gen = getattr(
            train_config,
            "disc_steps_per_gen",
            1,
        )

        self.gen_steps_per_disc = getattr(
            train_config,
            "gen_steps_per_disc",
            1,
        )


        self.ema_update_interval = getattr(
            train_config,
            "ema_update_interval",
            1,
        )
        if self.ema_update_interval < 1:
            raise ValueError("ema_update_interval must be positive")
        if self.disc_steps_per_gen < 1 or self.gen_steps_per_disc < 1:
            raise ValueError("disc_steps_per_gen and gen_steps_per_disc must be positive")

    def _optimizer_step(self, optimizer, parameters, accumulated_batches):
        """Average accumulated gradients, clip them, and update parameters."""
        parameters = list(parameters)
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.div_(accumulated_batches)
        if self.clip_grad_norm and self.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(parameters, self.clip_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    # -------------------------------------------------------------------------
    # Training loop
    # -------------------------------------------------------------------------
    def train(
        self,
        train_loader: DataLoader,
        validation_loader: Optional[DataLoader] = None,
    ):
        """
        Execute adversarial training.

        Before self.disc_start_epoch:
            only the generator is trained.

        From self.disc_start_epoch onward:
            both generator and discriminator are trained.
        """

        if self.ema is not None:
            self.ema.register(self.model_without_ddp.model)

        self.model.train()

        # Resume from callbacks, if available
        for cb in self.callbacks:
            if hasattr(cb, "resume"):
                cb.resume(self)

        self._call_callbacks("on_train_begin")

        for epoch in range(self.current_epoch, self.n_epoch):
            self.current_epoch = epoch
            self._stop_training = False

            use_discriminator = epoch >= self.disc_start_epoch

            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            self._call_callbacks("on_epoch_begin")

            epoch_loss_g = 0.0
            epoch_loss_d = 0.0

            n_gen_updates = 0
            n_disc_updates = 0
            n_gen_losses = 0
            n_disc_losses = 0
            gen_pending = 0
            disc_pending = 0

            self.model.train()
            self.opt_gen.zero_grad(set_to_none=True)
            self.opt_disc.zero_grad(set_to_none=True)

            progress_bar = self._progress(
                train_loader,
                desc=f"Epoch {epoch + 1}/{self.n_epoch}",
            )

            for batch_idx, batch in enumerate(progress_bar):
                self.current_batch = self.data_wrapper(batch)

                loss_g = None
                loss_d = None

                # -------------------------------------------------------------
                # Train discriminator only after warm-up
                # -------------------------------------------------------------
                if use_discriminator:
                    for _ in range(self.disc_steps_per_gen):
                        if self.is_distributed:
                            loss_d = self.model(
                                self.current_batch,
                                step="discriminator",
                            )
                        else:
                            loss_d = self.model_without_ddp.train_step_discriminator(
                                self.current_batch
                            )

                        if loss_d is None:
                            raise RuntimeError(
                                "train_step_discriminator returned None. "
                                "It must return a scalar torch.Tensor."
                            )
                        loss_d_out = normalize_step_output(
                            loss_d,
                            loss_key="loss_d",
                            context=f"{self.model_without_ddp.__class__.__name__}.train_step_discriminator",
                        )

                        loss_d = loss_d_out["loss"]

                        loss_d.backward()
                        disc_pending += 1
                        n_disc_losses += 1
                        if disc_pending == self.accumulate_grad_batches:
                            self._optimizer_step(
                                self.opt_disc,
                                self.model_without_ddp.discriminator.parameters(),
                                disc_pending,
                            )
                            disc_pending = 0
                            n_disc_updates += 1

                        epoch_loss_d += loss_d.item()

                # -------------------------------------------------------------
                # Train generator
                # -------------------------------------------------------------
                for _ in range(self.gen_steps_per_disc):
                    with _freeze_parameters(self.model_without_ddp.discriminator):
                        if self.is_distributed:
                            loss_g = self.model(
                                self.current_batch,
                                step="generator",
                                use_discriminator=use_discriminator,
                            )
                        else:
                            loss_g = self.model_without_ddp.train_step_generator(
                                self.current_batch,
                                use_discriminator=use_discriminator,
                            )

                    if loss_g is None:
                        raise RuntimeError(
                            "train_step_generator returned None. "
                            "It must return a scalar torch.Tensor."
                        )
                    loss_g_out = normalize_step_output(
                        loss_g,
                        loss_key="loss_g",
                        context=f"{self.model_without_ddp.__class__.__name__}.train_step_generator",
                    )
                    loss_g = loss_g_out["loss"]

                    loss_g.backward()
                    gen_pending += 1
                    n_gen_losses += 1
                    if gen_pending == self.accumulate_grad_batches:
                        self._optimizer_step(
                            self.opt_gen,
                            self.model_without_ddp.model.parameters(),
                            gen_pending,
                        )
                        gen_pending = 0
                        n_gen_updates += 1
                        self.gen_optimizer_steps += 1
                        if self.ema is not None and self.gen_optimizer_steps % self.ema_update_interval == 0:
                            self.ema.update(self.model_without_ddp.model)

                    epoch_loss_g += loss_g.item()

                # -------------------------------------------------------------
                # Batch logging state for callbacks
                # -------------------------------------------------------------
                self.loss_batch = {
                    "epoch": epoch,
                    "batch_idx": batch_idx,
                    "use_discriminator": use_discriminator,
                    "loss_g": float(loss_g.item()) if loss_g is not None else None,
                    "loss_d": float(loss_d.item()) if loss_d is not None else None,
                    "output_g": loss_g_out if loss_g is not None else None,
                    "output_d": loss_d_out if loss_d is not None else None,
                }

                progress_dict = {
                    "loss_g": f"{loss_g.item():.4f}"
                    if loss_g is not None
                    else "None",
                    "disc": "on" if use_discriminator else "off",
                }

                if loss_d is not None:
                    progress_dict["loss_d"] = f"{loss_d.item():.4f}"

                if self.is_main_process:
                    progress_bar.set_postfix(progress_dict)

                self._call_callbacks("on_batch_end")

            if disc_pending:
                self._optimizer_step(
                    self.opt_disc,
                    self.model_without_ddp.discriminator.parameters(),
                    disc_pending,
                )
                n_disc_updates += 1
            if gen_pending:
                self._optimizer_step(
                    self.opt_gen,
                    self.model_without_ddp.model.parameters(),
                    gen_pending,
                )
                n_gen_updates += 1
                self.gen_optimizer_steps += 1
                if self.ema is not None and self.gen_optimizer_steps % self.ema_update_interval == 0:
                    self.ema.update(self.model_without_ddp.model)

            # -----------------------------------------------------------------
            # Epoch summary
            # -----------------------------------------------------------------
            self.last_train_loss_g = epoch_loss_g / max(1, n_gen_losses)
            self.last_train_loss_g = float(
                reduce_mean(
                    torch.tensor(self.last_train_loss_g, device=self.device)
                ).item()
            )

            if use_discriminator:
                self.last_train_loss_d = epoch_loss_d / max(1, n_disc_losses)
                self.last_train_loss_d = float(
                    reduce_mean(
                        torch.tensor(self.last_train_loss_d, device=self.device)
                    ).item()
                )
            else:
                self.last_train_loss_d = None

            if self.last_train_loss_d is None:
                log.info(
                    f"[AdvTrainer] Epoch {epoch}: "
                    f"loss_g={self.last_train_loss_g:.6f}, "
                    f"loss_d=not_used, "
                    f"disc_status=off"
                )
            else:
                log.info(
                    f"[AdvTrainer] Epoch {epoch}: "
                    f"loss_g={self.last_train_loss_g:.6f}, "
                    f"loss_d={self.last_train_loss_d:.6f}, "
                    f"disc_status=on"
                )

            # -----------------------------------------------------------------
            # Validation
            # -----------------------------------------------------------------
            if epoch % self.eval_patience == 0 and validation_loader is not None:
                self.val_loss = self.eval(validation_loader)
            else:
                self.val_loss = None

            self._call_callbacks("on_validation_end")

            # -----------------------------------------------------------------
            # Scheduler step
            # -----------------------------------------------------------------
            if self.scheduler_g is not None:
                self.scheduler_g.step()

            # Do not step discriminator scheduler before discriminator starts.
            if self.scheduler_d is not None and use_discriminator:
                self.scheduler_d.step()

            self._call_callbacks("on_epoch_end")

            # -----------------------------------------------------------------
            # Early stopping
            # -----------------------------------------------------------------
            if self._stop_training:
                log.info("[AdvTrainer] Early stopping triggered.")
                break

        self._call_callbacks("on_train_end")

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------
    def eval(self, validation_loader: DataLoader) -> float:
        """
        Evaluate the generator.

        If model.eval_step exists, it is used.
        Otherwise, this falls back to train_step_generator with
        use_discriminator=False.
        """

        self.model.eval()

        total_loss = 0.0
        n_batches = len(validation_loader)

        with torch.no_grad():
            for batch in self._progress(
                validation_loader,
                desc=f"Validation: Epoch {self.current_epoch + 1}/{self.n_epoch}",
            ):
                batch_dict = self.data_wrapper(batch)

                if hasattr(self.model_without_ddp, "eval_step"):
                    loss = self.model_without_ddp.eval_step(batch_dict)
                elif self.is_distributed:
                    loss = self.model(
                        batch_dict,
                        step="generator",
                        use_discriminator=False,
                    )
                else:
                    loss = self.model_without_ddp.train_step_generator(
                        batch_dict,
                        use_discriminator=False,
                    )

                if loss is not None:
                    loss_out = normalize_step_output(
                        loss,
                        loss_key="loss_g",
                        context=f"{self.model_without_ddp.__class__.__name__}.eval_step",
                    )
                    loss = loss_out["loss"]
                    total_loss += loss.item() if torch.is_tensor(loss) else float(loss)

        mean_loss = total_loss / max(1, n_batches)
        mean_loss = float(
            reduce_mean(torch.tensor(mean_loss, device=self.device)).item()
        )

        log.info(f"[AdvTrainer] Validation loss: {mean_loss:.6f}")

        self.model.train()

        return mean_loss
