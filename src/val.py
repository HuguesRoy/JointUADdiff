"""Validation entrypoint using Hydra configuration.

This module exposes a `main(cfg: DictConfig)` function decorated with
`hydra.main`. It performs validation for reconstruction-based anomaly detection
models, supporting:
  - hyperparameter tuning
  - reconstruction statistics estimation
  - running a special predictor method on the validation set
"""

import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
from pathlib import Path
import logging
import sys

from models.base import UADModelBase, UADPredictorBase
from utils.runtime import runtime_device, with_runtime_device

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

log = logging.getLogger(__name__)

@hydra.main(config_path=None, config_name=None, version_base=None)
def main(cfg: DictConfig):
    """Main Hydra validation entry point."""

    log.info("Hydra logger initialized")
    log.info("Hydra config loaded")
    print(OmegaConf.to_yaml(cfg, resolve=True))
    device = runtime_device(cfg)


    val_dataset = instantiate(cfg.data.data_val) if "data_val" in cfg.data else None
    if val_dataset is None:
        log.warning("[Validator] No validation dataset found — exiting.")
        return
    log.info("Validation dataset loaded")

    val_loader = instantiate(cfg.dataloader.val_loader)(dataset=val_dataset)
    log.info("Validation dataloader instantiated")

    wrapper = instantiate(with_runtime_device(cfg.wrapper, device))
    log.info("Data wrapper loaded")

    predictor = instantiate(with_runtime_device(cfg.predictor, device))
    log.info(f"Predictor instantiated: {type(predictor).__name__}")

    metrics = (
        [instantiate(m_cfg) for m_cfg in cfg.metrics.values()]
        if "metrics" in cfg
        else []
    )
    log.info(f"Metrics loaded: {[m.name for m in metrics] if metrics else 'None'}")

    validator_partial = instantiate(with_runtime_device(cfg.validator, device))
    validator = validator_partial(
        predictor=predictor,
        data_wrapper=wrapper,
        device=device,
        metrics=metrics,
    )

    log.info(f"Validator instantiated: {type(validator).__name__}")

    log.info("Starting validation process...")

    actions = set(getattr(cfg, "actions", []))
    if not actions:
        log.warning("[Validator] No actions requested in cfg.validator.actions")
        return

    best_params = None
    best_score = None

    # 1) Hyperparameter tuning
    if "tune_params" in actions:
        if "param_grid" in cfg:
            select_metric = getattr(
                cfg, "select_metric", (metrics[0].name if metrics else "mse")
            )
            mode = getattr(cfg, "sweep_mode", "grid")

            best_params, best_score = validator.tune_params(
                val_loader,
                param_grid=cfg.param_grid,
                select_metric=select_metric,
                mode=mode,
            )

            log.info(
                f"[Validator] Best validation parameters: {best_params}, score={best_score:.6f}"
            )
        else:
            log.warning(
                "[Validator] 'tune_params' requested but no param_grid provided - skipping."
            )

    # 2) Reconstruction statistics
    if "compute_stats" in actions:
        stats = validator.compute_reconstruction_stats(val_loader, params=best_params)

        if "metrics" in stats:
            m = getattr(cfg, "select_metric", (metrics[0].name if metrics else "mse"))
            log.info(
                f"[Validator] Stats ({m}) — mean={stats['metrics'][m]['mean']:.6f}, std={stats['metrics'][m]['std']:.6f}"
            )
        else:
            log.info(f"[Validator] Stats — {stats}")

    # 3) Run a specific validator method
    if "run_method" in actions:
        method_name = getattr(cfg, "method_name", None)
        method_kwargs = dict(getattr(cfg, "method_kwargs", {}))

        if method_name is None:
            raise ValueError(
                "[Validator] 'run_method' requested but cfg.validator.method_name is missing."
            )

        if not hasattr(validator, method_name):
            raise AttributeError(
                f"[Validator] Validator {type(validator).__name__} has no method '{method_name}'"
            )

        # Optional: auto-pass best_params when supported and not explicitly given
        if "params" not in method_kwargs:
            method_kwargs["params"] = best_params

        method = getattr(validator, method_name)
        method(val_loader, **method_kwargs)

        log.info(f"[Validator] Finished running validator method '{method_name}'.")


if __name__ == "__main__":
    main()
