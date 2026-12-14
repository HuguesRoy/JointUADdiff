from .ema import EMA, EMAHelper
from .ddp import is_ddp_model, is_distributed, is_main_process, unwrap_model
from interfaces.outputs import normalize_prediction_output, normalize_step_output


def __getattr__(name):
    """Load optional data and Hydra helpers only when they are requested."""
    if name in {"CapsDataset_with_conversion", "DataLoaderWrapper"}:
        from . import factories

        return getattr(factories, name)
    if name == "load_model_from_config":
        from .model_utils import load_model_from_config

        return load_model_from_config
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
