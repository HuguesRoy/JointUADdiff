"""Training entrypoint using Hydra configuration.

This module exposes a `main(cfg: DictConfig)` function decorated with
`hydra.main`. It supports both standard and adversarial training workflows,
depending on the configured `trainer` target.

Responsibilities:
    - Load datasets
    - Instantiate model(s), optimizers, EMA, callbacks, and wrapper
    - Launch Trainer or AdversarialTrainer depending on cfg.trainer._target_
"""

import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
from pathlib import Path
import logging
import torch
import sys
from models.base import UADAdversarialBaseModel, UADBaseModel
from base_models import AdversarialBaseModel, BaseModel
from utils.ddp import (
    cleanup_distributed,
    init_distributed,
    is_main_process,
    make_distributed_sampler,
    wrap_ddp,
)
from utils.runtime import runtime_device, with_runtime_device
from callbacks.callbacks import CheckpointCallback

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

log = logging.getLogger(__name__)


def load_callbacks(callbacks_list, cfg):
    """
    Load callback configs from configs/callbacks/<name>.yaml and instantiate them.

    - callbacks_list: list[str] like ["model_checkpoint", "logger", "sample_save"]
    - cfg: the already-composed Hydra cfg (DictConfig)
    """
    # Where your repo configs live (works under submitit because it uses original cwd)
    config_root = Path(hydra.utils.get_original_cwd()) / "configs" / "callbacks"

    callback_objects = []

    for cb_name in callbacks_list:
        path = config_root / f"{cb_name}.yaml"
        log.info(f"[Callbacks] Loading {path}")

        if not path.exists():
            raise FileNotFoundError(f"Callback config not found: {path}")

        cb_cfg = OmegaConf.load(path)

        # Your callback yamls look like:
        # checkpoint:
        #   _target_: ...
        #   output_dir: ${trainer.output_dir}
        #
        # so unwrap the first key ("checkpoint", "logger", ...)
        cb_subcfg = list(cb_cfg.values())[0]
        if len(cb_subcfg) == 1 and "_target_" not in cb_subcfg:
            cb_subcfg = list(cb_subcfg.values())[0]

        # Resolve ${trainer.output_dir} etc against the global cfg
        # This merges under a root so interpolations like ${trainer.output_dir} work.
        merged = OmegaConf.merge(cfg, {"__cb__": cb_subcfg})
        cb_resolved = merged["__cb__"]

        cb_instance = instantiate(cb_resolved)
        callback_objects.append(cb_instance)

    return callback_objects



@hydra.main(config_path=None, config_name=None, version_base=None)
def main(cfg: DictConfig):
    """Main Hydra training entry point."""

    OmegaConf.resolve(cfg)

    dist_info = init_distributed(cfg.get("distributed", None))
    device = runtime_device(cfg, dist_info)

    log.info("Hydra logger initialized")
    log.info("Hydra config loaded")
    if is_main_process():
        log.info(
            "Runtime: torch=%s cuda=%s cuda_available=%s cuda_device_count=%s device=%s",
            torch.__version__,
            torch.version.cuda,
            torch.cuda.is_available(),
            torch.cuda.device_count(),
            device,
        )
        print(OmegaConf.to_yaml(cfg, resolve=True))


    # -------------------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------------------
    train_dataset = instantiate(cfg.data.data_train)
    val_dataset = instantiate(cfg.data.data_val) if "data_val" in cfg.data else None
    log.info("Datasets loaded successfully")

    # -------------------------------------------------------------------------
    # Dataloaders
    # -------------------------------------------------------------------------
    train_shuffle = bool(cfg.dataloader.train_loader.get("shuffle", False))
    train_drop_last = bool(cfg.dataloader.train_loader.get("drop_last", False))
    train_sampler = make_distributed_sampler(
        train_dataset,
        shuffle=train_shuffle,
        drop_last=train_drop_last,
    )
    partial_train_loader = instantiate(cfg.dataloader.train_loader)
    train_loader_kwargs = {"dataset": train_dataset}
    if train_sampler is not None:
        train_loader_kwargs.update(sampler=train_sampler, shuffle=False)
    train_loader = partial_train_loader(**train_loader_kwargs)

    val_sampler = None
    if val_dataset is not None:
        val_drop_last = bool(cfg.dataloader.val_loader.get("drop_last", False))
        val_sampler = make_distributed_sampler(
            val_dataset,
            shuffle=False,
            drop_last=val_drop_last,
        )

    val_loader_kwargs = {"dataset": val_dataset}
    if val_sampler is not None:
        val_loader_kwargs.update(sampler=val_sampler, shuffle=False)
    val_loader = (
        instantiate(cfg.dataloader.val_loader)(**val_loader_kwargs)
        if val_dataset is not None
        else None
    )
    log.info("Dataloaders instantiated")

    # -------------------------------------------------------------------------
    # Callbacks, EMA, Wrapper
    # -------------------------------------------------------------------------
    
    callbacks = []
    if "callbacks" in cfg and cfg.callbacks is not None:
        callbacks = [instantiate(cb_cfg) for cb_cfg in cfg.callbacks.values()]

    resume_cfg = cfg.get("resume")
    if resume_cfg is not None and resume_cfg.get("enabled", False):
        checkpoint = resume_cfg.get("checkpoint")
        if not checkpoint:
            raise ValueError("resume.enabled requires resume.checkpoint")
        checkpoint_callbacks = [
            callback for callback in callbacks if isinstance(callback, CheckpointCallback)
        ]
        if not checkpoint_callbacks:
            raise ValueError("resume.enabled requires a CheckpointCallback")
        for callback in checkpoint_callbacks:
            callback.resume_from = checkpoint

    log.info(f"[Hydra] Loaded callbacks: {[type(cb).__name__ for cb in callbacks]}")


    wrapper_cfg = with_runtime_device(cfg.wrapper, device)
    wrapper = instantiate(wrapper_cfg)
    ema = instantiate(cfg.ema) if "ema" in cfg else None
    log.info("Callbacks, Wrapper, and EMA loaded")

    # -------------------------------------------------------------------------
    # Choose trainer type
    # -------------------------------------------------------------------------
    trainer_target = cfg.trainer._target_

    if "AdversarialTrainer" in trainer_target:
        log.info("Initializing Adversarial training setup")

        # Instantiate generator and discriminator separately
        model_cfg_train = with_runtime_device(cfg.model, device)
        model = instantiate(model_cfg_train)
        if not isinstance(model, (UADAdversarialBaseModel, AdversarialBaseModel)):
            raise TypeError(
                f"Configured adversarial model must inherit UADAdversarialBaseModel, AdversarialBaseModel, got {type(model).__name__}"
            )
        log.info(
            f"Loaded Generator: {cfg.model.model._target_} | "
            f"Discriminator: {cfg.model.discriminator._target_}"
        )

        # Optimizers
        opt_gen = instantiate(cfg.optimizer_model)(model.model.parameters())
        opt_disc = instantiate(cfg.optimizer_discriminator)(
            model.discriminator.parameters()
        )
        model = wrap_ddp(model, cfg.get("distributed", None))

        # Trainer
        trainer_partial = instantiate(cfg.trainer)
        trainer = trainer_partial(
            model=model,
            optim_g=opt_gen,
            optim_d=opt_disc,
            data_wrapper=wrapper,
            device=device,
            output_dir=cfg.trainer.output_dir,
            callbacks=callbacks,
            ema=ema,
        )

    else:
        log.info("Initializing Standard training setup")

        # Standard single-model setup
        model_cfg_train = with_runtime_device(cfg.model, device)
        model = instantiate(model_cfg_train)
        if not isinstance(model, (UADBaseModel, BaseModel)):
            raise TypeError(
                f"Expected model to be an instance of UADBaseModel or BaseModel, "
                f"got {type(model).__name__}."
            )
        optimizer = instantiate(cfg.optimizer)(model.parameters())
        
        scheduler = instantiate(cfg.scheduler, optimizer = optimizer) if "scheduler" in cfg else None
        model = wrap_ddp(model, cfg.get("distributed", None))

        trainer_partial = instantiate(cfg.trainer)
        trainer = trainer_partial(
            model = model,
            optimizer=optimizer,
            data_wrapper=wrapper,
            device=device,
            callbacks=callbacks,
            ema=ema,
            scheduler = scheduler,
            output_dir=cfg.trainer.output_dir,
        )

    log.info("Launching training process")
    try:
        trainer.train(train_loader=train_loader, validation_loader=val_loader)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
