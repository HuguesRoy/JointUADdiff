"""Training callbacks utilities.

This module contains lightweight callback classes used by the training
loop. Callbacks provide hooks that are invoked at key points during
training (train begin/end, epoch begin/end, batch end, validation end,
... ). Implementations included are simple examples such as checkpointing,
CSV logging and timing utilities.

Users can extend `Callback` and override the hook methods they need.
"""

import os
import csv
import torch
import logging
import math
from utils.ddp import unwrap_model

log = logging.getLogger(__name__)

class Callback:
    """Base callback class exposing training hooks.

    Subclasses can override any of these methods to receive training
    lifecycle events from the `Trainer`.
    """

    def on_train_begin(self, trainer):
        """Called once before training starts.

        Parameters
        ----------
        trainer : Trainer
            The Trainer instance invoking the callback.
        """
        pass

    def on_epoch_begin(self, trainer):
        """Called at the beginning of each epoch."""
        pass

    def on_batch_end(self, trainer):
        """Called after each training batch is processed."""
        pass

    def on_epoch_end(self, trainer):
        """Called at the end of each epoch."""
        pass

    def on_validation_end(self, trainer):
        """Called after validation has completed for the epoch."""
        pass

    def on_train_end(self, trainer):
        """Called once after training finishes (natural stop or early stop)."""
        pass


class CheckpointCallback(Callback):
    """Callback that saves checkpoints for both Trainer and AdversarialTrainer."""

    def __init__(self, output_dir, every_n_epochs=5, save_best_only=True, resume_from=None):
        self.output_dir = output_dir
        self.every_n_epochs = every_n_epochs
        self.save_best_only = save_best_only
        self.resume_from = resume_from
        self.best_val_loss = float("inf")

    def _save(self, trainer, folder="checkpoints", tag="checkpoint.pt"):
        """Serialize trainer state to disk."""
        ckpt = {
            "epoch": trainer.current_epoch,
            "best_val_loss": self.best_val_loss,
        }
        model_to_save = unwrap_model(trainer.model)

        # Check trainer type
        if trainer.__class__.__name__ == "AdversarialTrainer":
            ckpt.update(
                {
                    "model": model_to_save.state_dict(),
                    "opt_g": trainer.opt_gen.state_dict(),
                    "opt_d": trainer.opt_disc.state_dict(),
                    "gen_optimizer_steps": trainer.gen_optimizer_steps,
                }
            )
            if getattr(trainer, "scheduler_g", None):
                ckpt["scheduler_g"] = trainer.scheduler_g.state_dict()
            if getattr(trainer, "scheduler_d", None):
                ckpt["scheduler_d"] = trainer.scheduler_d.state_dict()
        else:
            ckpt.update(
                {
                    "model": model_to_save.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                }
            )
            if getattr(trainer, "scheduler", None):
                ckpt["scheduler"] = trainer.scheduler.state_dict()
            if getattr(trainer, "scaler", None):
                ckpt["scaler"] = trainer.scaler.state_dict()

        if getattr(trainer, "ema", None):
            ckpt["ema"] = trainer.ema.state_dict()

        # Save to disk
        ckpt_folder = os.path.join(self.output_dir, folder)
        os.makedirs(ckpt_folder, exist_ok=True)
        ckpt_path = os.path.join(ckpt_folder, tag)
        torch.save(ckpt, ckpt_path)
        return ckpt_path

    def on_validation_end(self, trainer):
        if trainer.val_loss is not None and trainer.val_loss < self.best_val_loss:
            self.best_val_loss = trainer.val_loss
            path = self._save(trainer, "best_loss", "best.pt")
            log.info(f"[Checkpoint] New best model saved at {path}")

    def on_epoch_end(self, trainer):
        # Always save current epoch, overwritten each epoch
        path = self._save(trainer, "checkpoints", "current.pt")
        log.info(f"[Checkpoint] Saved current checkpoint at {path}")

        # Save persistent checkpoint every N epochs
        if trainer.current_epoch % self.every_n_epochs == 0:
            path = self._save(
                trainer, "checkpoints", f"epoch_{trainer.current_epoch}.pt"
            )
            log.info(f"[Checkpoint] Saved checkpoint at {path}")

        # Save final model
        if trainer.current_epoch == trainer.n_epoch - 1:
            path = self._save(
                trainer, "checkpoints", f"epoch_{trainer.current_epoch}.pt"
            )
            log.info(f"[Checkpoint] Saved final model at {path}")

    def resume(self, trainer):
        if self.resume_from is None:
            return
        ckpt_path = os.fspath(self.resume_from)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint to resume does not exist: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=trainer.device, weights_only=False)

        if trainer.__class__.__name__ == "AdversarialTrainer":
            unwrap_model(trainer.model).load_state_dict(ckpt["model"])
            trainer.opt_gen.load_state_dict(ckpt["opt_g"])
            trainer.opt_disc.load_state_dict(ckpt["opt_d"])

            for opt in [trainer.opt_gen, trainer.opt_disc]:
                for state in opt.state.values():
                    for k, v in state.items():
                        if torch.is_tensor(v):
                            state[k] = v.to(trainer.device)

            if getattr(trainer, "scheduler_g", None) and "scheduler_g" in ckpt:
                trainer.scheduler_g.load_state_dict(ckpt["scheduler_g"])
            if getattr(trainer, "scheduler_d", None) and "scheduler_d" in ckpt:
                trainer.scheduler_d.load_state_dict(ckpt["scheduler_d"])
            trainer.gen_optimizer_steps = ckpt.get("gen_optimizer_steps", 0)
        else:
            unwrap_model(trainer.model).load_state_dict(ckpt["model"])
            trainer.optimizer.load_state_dict(ckpt["optimizer"])
            for state in trainer.optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(trainer.device)

            if getattr(trainer, "scheduler", None) and "scheduler" in ckpt:
                trainer.scheduler.load_state_dict(ckpt["scheduler"])
            if getattr(trainer, "scaler", None) and "scaler" in ckpt:
                trainer.scaler.load_state_dict(ckpt["scaler"])

        if getattr(trainer, "ema", None) and "ema" in ckpt:
            trainer.ema.load_state_dict(ckpt["ema"])

        trainer.current_epoch = ckpt.get("epoch", 0) + 1
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        log.info(
            f"[Checkpoint] Resumed from {ckpt_path} (epoch {trainer.current_epoch})"
        )

class LoggerCallback(Callback):
    """Logs epoch-level metrics for both Trainer and AdversarialTrainer."""

    def __init__(self, output_dir: str, filename: str = "train_log.csv"):
        self.output_dir = output_dir
        self.filename = filename
        self.filepath = os.path.join(output_dir, filename)
        self._file = None
        self._writer = None

    def on_train_begin(self, trainer):
        import csv

        os.makedirs(self.output_dir, exist_ok=True)

        is_new_run = (trainer.current_epoch == 0) or not os.path.exists(self.filepath)
        mode = "w" if is_new_run else "a"

        self._file = open(self.filepath, mode, newline="")

        if trainer.__class__.__name__ == "AdversarialTrainer":
            fieldnames = ["epoch", "train_loss_g", "train_loss_d", "val_loss"]
        else:
            fieldnames = ["epoch", "train_loss", "val_loss"]

        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)

        if is_new_run:
            self._writer.writeheader()

    def on_epoch_end(self, trainer):
        if trainer.__class__.__name__ == "AdversarialTrainer":
            row = {
                "epoch": trainer.current_epoch,
                "train_loss_g": getattr(trainer, "last_train_loss_g", None),
                "train_loss_d": getattr(trainer, "last_train_loss_d", None),
                "val_loss": getattr(trainer, "val_loss", None),
            }
        else:
            row = {
                "epoch": trainer.current_epoch,
                "train_loss": getattr(trainer, "last_train_loss", None),
                "val_loss": getattr(trainer, "val_loss", None),
            }

        self._writer.writerow(row)
        self._file.flush()
        log.info(f"[Logger] Epoch {trainer.current_epoch}: {row}")

    def on_train_end(self, trainer):
        if self._file is not None:
            self._file.close()


class WandbCallback(Callback):
    """Logs training metrics to Weights & Biases."""

    def __init__(
        self,
        project: str,
        output_dir: str,
        entity: str | None = None,
        run_name: str | None = None,
        tags=None,
        mode: str = "online",
        log_every_n_batches: int = 0,
        log_model: bool = False,
    ):
        self.project = project
        self.entity = entity
        self.run_name = run_name
        self.tags = list(tags) if tags is not None else []
        self.mode = mode
        self.log_every_n_batches = int(log_every_n_batches)
        self.log_model = bool(log_model)
        self.output_dir = output_dir

        self._wandb = None
        self._run = None
        self._enabled = True

    def on_train_begin(self, trainer):
        try:
            import wandb
        except Exception as exc:
            self._enabled = False
            log.warning(
                f"[WandbCallback] wandb import failed, disabling callback: {exc}"
            )
            return

        os.makedirs(self.output_dir, exist_ok=True)

        self._wandb = wandb
        self._run = wandb.init(
            project=self.project,
            entity=self.entity,
            name=self.run_name,
            tags=self.tags,
            mode=self.mode,
            dir=self.output_dir,
        )

        if self.log_model:
            self._wandb.watch(unwrap_model(trainer.model), log="all", log_freq=100)

        log.info(
            f"[WandbCallback] Initialized run: {self._run.name} ({self._run.id})"
        )

    def on_batch_end(self, trainer):
        if not self._enabled or self._run is None or self.log_every_n_batches <= 0:
            return

        info = trainer.loss_batch
        batch_idx = info["batch_idx"]
        if (batch_idx + 1) % self.log_every_n_batches != 0:
            return

        payload = {"epoch": trainer.current_epoch, "batch_idx": batch_idx}
        if trainer.__class__.__name__ == "AdversarialTrainer":
            payload["train/loss_g_batch"] = info.get("loss_g")
            payload["train/loss_d_batch"] = info.get("loss_d")
        else:
            payload["train/loss_batch"] = info.get("value")

        self._wandb.log(payload)

    def on_epoch_end(self, trainer):
        if not self._enabled or self._run is None:
            return

        payload = {"epoch": trainer.current_epoch}
        if trainer.__class__.__name__ == "AdversarialTrainer":
            payload["train/loss_g"] = getattr(trainer, "last_train_loss_g", None)
            payload["train/loss_d"] = getattr(trainer, "last_train_loss_d", None)
        else:
            payload["train/loss"] = getattr(trainer, "last_train_loss", None)

        val_loss = getattr(trainer, "val_loss", None)
        if val_loss is not None:
            payload["val/loss"] = val_loss

        self._wandb.log(payload)

    def on_train_end(self, trainer):
        if not self._enabled or self._run is None:
            return
        self._wandb.finish()
        self._run = None

class BatchLossLogger(Callback):
    """
    Logs batch-wise loss values for both Trainer and AdversarialTrainer,
    optionally writing them to CSV.
    """

    def __init__(self, output_dir: str | None = None, log_every: int = 10):
        self.output_dir = output_dir
        self.log_every = log_every
        self.batch_log = []
        self.csv_path = None

        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)
            self.csv_path = os.path.join(self.output_dir, "batch_loss.csv")

    def on_batch_end(self, trainer):
        info = trainer.loss_batch
        epoch, batch_idx = info["epoch"], info["batch_idx"]

        # Detect trainer type and extract losses accordingly
        if trainer.__class__.__name__ == "AdversarialTrainer":
            loss_g = info.get("loss_g")
            loss_d = info.get("loss_d")
            loss_str = f"G: {loss_g:.6f}" if loss_g is not None else ""
            if loss_d is not None:
                loss_str += f" | D: {loss_d:.6f}"
            self.batch_log.append((epoch, batch_idx, loss_g, loss_d))
        else:
            loss_value = info.get("value")
            loss_str = f"{loss_value:.6f}"
            self.batch_log.append((epoch, batch_idx, loss_value))

        # Log periodically
        if batch_idx % self.log_every == 0:
            log.info(f"[BatchLossLogger] Epoch {epoch} Batch {batch_idx} {loss_str}")

        # Optionally write to CSV
        if self.csv_path:
            import csv
            write_header = not os.path.exists(self.csv_path)
            with open(self.csv_path, mode="a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    if trainer.__class__.__name__ == "AdversarialTrainer":
                        writer.writerow(["epoch", "batch_idx", "loss_g", "loss_d"])
                    else:
                        writer.writerow(["epoch", "batch_idx", "loss"])
                if trainer.__class__.__name__ == "AdversarialTrainer":
                    writer.writerow([epoch, batch_idx, loss_g, loss_d])
                else:
                    writer.writerow([epoch, batch_idx, loss_value])



class EpochLossCSVLogger(Callback):
    """Logs epoch-wise train and validation losses for both Trainer and AdversarialTrainer."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.train_loss_file = os.path.join(self.output_dir, "train_loss.csv")
        self.val_loss_file = os.path.join(self.output_dir, "val_loss.csv")

        # Create CSV headers if missing
        if not os.path.exists(self.train_loss_file):
            with open(self.train_loss_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss_g", "train_loss_d", "train_loss"])

        if not os.path.exists(self.val_loss_file):
            with open(self.val_loss_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "val_loss"])

    def on_epoch_end(self, trainer):
        """Append epoch-level training losses."""
        with open(self.train_loss_file, "a", newline="") as f:
            writer = csv.writer(f)
            if trainer.__class__.__name__ == "AdversarialTrainer":
                writer.writerow(
                    [
                        trainer.current_epoch,
                        getattr(trainer, "last_train_loss_g", None),
                        getattr(trainer, "last_train_loss_d", None),
                        None,
                    ]
                )
                log.info(
                    f"[EpochLossCSVLogger] Epoch {trainer.current_epoch} "
                    f"G={trainer.last_train_loss_g:.4f}, D={trainer.last_train_loss_d:.4f}"
                )
            else:
                writer.writerow(
                    [
                        trainer.current_epoch,
                        None,
                        None,
                        getattr(trainer, "last_train_loss", None),
                    ]
                )
                log.info(
                    f"[EpochLossCSVLogger] Epoch {trainer.current_epoch} "
                    f"train_loss={trainer.last_train_loss:.4f}"
                )

    def on_validation_end(self, trainer):
        """Append validation loss."""
        with open(self.val_loss_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([trainer.current_epoch, getattr(trainer, "val_loss", None)])
        log.info(
            f"[EpochLossCSVLogger] Logged val loss for epoch {trainer.current_epoch}"
        )


class Timer(Callback):
    import time
    def on_epoch_begin(self, trainer):
        """Record start time for the epoch."""
        self.start_time = self.time.time()

    def on_epoch_end(self, trainer):
        """Compute and print epoch duration."""
        duration = self.time.time() - self.start_time
        log.info(f"[Timer] Epoch {trainer.current_epoch} duration: {duration:.2f}s")


class GradientClippingLogger(Callback):
    def on_batch_end(self, trainer, loss):
        """Compute and print the gradient norm after clipping.

        Note: this is a monitoring callback and does not perform clipping
        itself. It assumes gradients are available on trainer.model.
        """
        total_norm = 0
        for p in unwrap_model(trainer.model).parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm**0.5
        log.info(
            f"[GradientClippingLogger] Gradient norm after clipping: {total_norm:.4f}"
        )

# src/callbacks/image_callback.py
import math
import os

import torch


class ImageCallback(Callback):
    def __init__(
        self,
        output_dir,
        every_n_epochs=5,
        n_samples=16,
        use_dict=False,
    ):
        self.output_dir = os.path.join(output_dir, "samples")
        os.makedirs(self.output_dir, exist_ok=True)

        self.every_n_epochs = every_n_epochs
        self.n_samples = n_samples
        self.use_dict = use_dict

    def on_epoch_end(self, trainer):
        from torchvision.utils import save_image

        epoch = trainer.current_epoch + 1

        if epoch % self.every_n_epochs != 0:
            return

        model = unwrap_model(trainer.model)
        was_training = model.training
        model.eval()

        with torch.no_grad():
            if self.use_dict:
                samples = model.sample_train(
                    self.n_samples,
                    batch=trainer.current_batch,
                )
            else:
                samples = model.sample_train(self.n_samples)

        # Expected shape: [B, C, H, W].
        if samples.ndim != 4:
            raise ValueError(
                f"Expected samples with shape [B, C, H, W], "
                f"but received {tuple(samples.shape)}."
            )

        n_channels = samples.shape[1]

        if n_channels not in (1, 3):
            raise ValueError(
                f"save_image expects 1 or 3 channels, "
                f"but received C={n_channels}."
            )

        # C=1 is saved as grayscale.
        # C=3 is saved directly as RGB.
        samples = samples.detach().float().cpu()

        n_images = samples.shape[0]
        nrow = max(
            1,
            min(n_images, math.ceil(math.sqrt(n_images))),
        )

        output_path = os.path.join(
            self.output_dir,
            f"epoch_{epoch:04d}.png",
        )

        save_image(
            samples,
            output_path,
            normalize=True,
            value_range=(-1, 1),
            nrow=nrow,
        )

        if was_training:
            model.train()

        print(
            f"[ImageCallback] Saved {n_images} samples "
            f"with {n_channels} channel(s) at epoch {epoch}: "
            f"{output_path}"
        )

import os
import time
import subprocess
import torch


class ResourceMonitorCallback(Callback):
    """
    Monitor memory, throughput, CPU usage, and GPU utilization.
    Intended for HPC runs, including multi-GPU jobs.
    """
    def __init__(self, interval: int = 50, batch_size: int | None = None):
        import psutil

        self.interval = interval
        self.batch_size = batch_size
        self.process = psutil.Process()
        self.t0 = None
        self.batch_t0 = None

    def on_train_begin(self, trainer):
        self.t0 = time.perf_counter()
        self.batch_t0 = time.perf_counter()
        log.info("[Resource] Monitoring started")

    def on_epoch_begin(self, trainer):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.batch_t0 = time.perf_counter()
        self._log_resources(trainer, "[Epoch begin]")

    def on_batch_end(self, trainer):
        batch_idx = trainer.loss_batch["batch_idx"] + 1

        if self.interval > 0 and batch_idx % self.interval == 0:
            now = time.perf_counter()
            elapsed = now - self.batch_t0
            self.batch_t0 = now

            self._log_resources(
                trainer,
                f"[Epoch {trainer.current_epoch}] Batch {batch_idx}",
                elapsed=elapsed,
                n_batches=self.interval,
            )

    def on_validation_end(self, trainer):
        self._log_resources(trainer, f"[Epoch {trainer.current_epoch}] After validation")

    def on_train_end(self, trainer):
        self._log_resources(trainer, "[Train end]")
        log.info("[Resource] Monitoring stopped")

    def _log_resources(self, trainer, prefix: str, elapsed=None, n_batches=None):
        rank = int(os.environ.get("RANK", 0))
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        cpu_rss = self.process.memory_info().rss / 1024**3
        cpu_percent = self.process.cpu_percent(interval=None)

        msg = (
            f"{prefix} | rank={rank} local_rank={local_rank} "
            f"| CPU RSS={cpu_rss:.2f} GB CPU={cpu_percent:.1f}%"
        )

        if elapsed is not None and n_batches is not None:
            step_time = elapsed / n_batches
            msg += f" | step_time={step_time:.3f}s"

            batch_size = self.batch_size or getattr(trainer, "batch_size", None)
            if batch_size is not None:
                throughput = batch_size * n_batches / elapsed
                msg += f" | throughput={throughput:.1f} samples/s"

        if torch.cuda.is_available():
            device = torch.cuda.current_device()

            alloc = torch.cuda.memory_allocated(device) / 1024**3
            reserved = torch.cuda.memory_reserved(device) / 1024**3
            peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**3
            peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
            total = torch.cuda.get_device_properties(device).total_memory / 1024**3

            gpu_util, gpu_mem_util = self._query_nvidia_smi(device)

            msg += (
                f" | GPU mem alloc={alloc:.2f}/{total:.2f} GB"
                f" reserved={reserved:.2f} GB"
                f" peak_alloc={peak_alloc:.2f} GB"
                f" peak_reserved={peak_reserved:.2f} GB"
            )

            if gpu_util is not None:
                msg += f" | GPU util={gpu_util:.0f}% mem_util={gpu_mem_util:.0f}%"

        log.info(msg)

    def _query_nvidia_smi(self, device_id: int):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={device_id}",
                    "--query-gpu=utilization.gpu,utilization.memory",
                    "--format=csv,noheader,nounits",
                ],
                encoding="utf-8",
            )
            gpu_util, mem_util = out.strip().split(",")
            return float(gpu_util), float(mem_util)
        except Exception:
            return None, None
