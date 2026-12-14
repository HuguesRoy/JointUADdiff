"""Strict checkpoint loading for EDM and spatial variance models."""
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from utils.ema import EMA


def load_checkpoint_model(cfg_path, checkpoint_path, device='cpu', use_ema=False,
                      frozen_config=None, frozen_checkpoint=None, require_variance=False):
    cfg = OmegaConf.load(cfg_path)
    model_cfg = cfg.model if 'model' in cfg else cfg
    if require_variance:
        allowed = {f'models.dps_uad.model.model_variance_{v}.SpatialVarianceModel' for v in (1, 3)}
        if model_cfg.get('_target_') not in allowed:
            raise ValueError(f'Unsupported variance model: {model_cfg.get("_target_")}')
        # Preserve the saved self_condition flag and variance floor, especially for v3.
        if not frozen_config or not frozen_checkpoint:
            raise ValueError('Supply both frozen-model config and checkpoint paths')
        # Override only relocated references; preserve the saved frozen EMA choice.
        model_cfg.frozen_model._target_ = 'utils.checkpoints.load_checkpoint_model'
        model_cfg.frozen_model.cfg_path = str(frozen_config)
        model_cfg.frozen_model.checkpoint_path = str(frozen_checkpoint)
        model_cfg.frozen_model.device = device
        model_cfg.frozen_model.pop('key', None)
    # Map the legacy checkpoint class name to the local implementation.
    legacy = 'models.anoddpm.model.networks.UNet2DModel'
    if model_cfg.network.get('_target_') == legacy:
        model_cfg.network._target_ = 'models.dps_uad.model.networks.Unet'
    model = instantiate(model_cfg)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint.get('model', checkpoint), strict=True)
    if use_ema:
        ema = EMA()
        ema.load_state_dict(checkpoint['ema'])
        missing = [n for n, p in model.named_parameters() if p.requires_grad and n not in ema.shadow]
        if missing:
            raise ValueError(f'Missing EMA weights: {missing[:10]}')
        ema.apply_to(model)
    return model.eval().to(device)

def load_variance_model(cfg_path, checkpoint_path, frozen_config, frozen_checkpoint,
                        device='cpu', use_ema=False, seed=11):
    """Load version 1 or 3 with explicit frozen EDM paths and strict weight checks."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    return load_checkpoint_model(cfg_path, checkpoint_path, device=device, use_ema=use_ema,
                             frozen_config=frozen_config, frozen_checkpoint=frozen_checkpoint,
                             require_variance=True)
