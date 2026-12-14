import copy
import torch
import torch.nn as nn
from typing import Dict, Optional, Any


def copy_mod(mod: nn.Module) -> nn.Module:
    """Recursively copy a module (shallow for params, deep for children)."""
    new_mod = copy.copy(mod)
    new_mod._parameters = copy.copy(mod._parameters)
    new_mod._buffers = copy.copy(mod._buffers)
    new_mod._modules = {n: copy_mod(c) for n, c in mod._modules.items()}
    return new_mod


class EMA:
    """Track trainable parameters with an exponential moving average.

    Shadow tensors live on CPU. Floating point parameters use ``mu * old +
    (1 - mu) * current``; buffers are copied directly after each update so
    integer counters and normalization statistics remain valid.
    """

    def __init__(self, mu: float = 0.999, update_buffers: bool = True):
        if not 0.0 <= mu <= 1.0:
            raise ValueError("EMA mu must be in [0, 1]")
        self.mu = mu
        self.update_buffers = update_buffers
        self.shadow: Dict[str, torch.Tensor] = {}

    def register(self, module: nn.Module):
        """Initialize shadow tensors from ``module`` before training or resume."""
        device = torch.device("cpu")
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.detach().clone().to(device)

        if self.update_buffers:
            for name, buf in module.named_buffers():
                self.shadow[f"buffer:{name}"] = buf.detach().cpu().clone()

    def update(self, module: nn.Module):
        """Apply one EMA update after a successful optimizer step."""
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name].mul_(self.mu).add_(
                    param.detach().to(device="cpu", dtype=self.shadow[name].dtype),
                    alpha=1.0 - self.mu,
                )

        if self.update_buffers:
            for name, buf in module.named_buffers():
                self.shadow[f"buffer:{name}"].copy_(buf.detach().cpu())

    def apply_to(self, module: nn.Module):
        """Copy shadow tensors into ``module`` on its parameter devices."""
        for name, param in module.named_parameters():
            if param.requires_grad and name in self.shadow:
                param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

        if self.update_buffers:
            for name, buf in module.named_buffers():
                key = f"buffer:{name}"
                if key in self.shadow:
                    buf.data.copy_(self.shadow[key].to(device=buf.device, dtype=buf.dtype))

    def copy_model(self, module: nn.Module) -> nn.Module:
        module_copy = copy.deepcopy(module)
        self.apply_to(module_copy)
        return module_copy

    def state_dict(self) -> Dict[str,Any]:
        """Return a serializable state dictionary."""
        return {
            "mu": self.mu,
            "update_buffers": self.update_buffers,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state_dict: Dict[str,Any]):
        """Load the EMA state dictionary."""
        # Handle legacy case where only shadow weights were saved
        if all(isinstance(v, torch.Tensor) for v in state_dict.values()):
            self.shadow = {k: v.cpu() for k, v in state_dict.items()}
            return

        # Modern case: full EMA state dict
        self.mu = state_dict.get("mu", self.mu)
        self.update_buffers = state_dict.get("update_buffers", self.update_buffers)
        shadow = state_dict.get("shadow", {})
        self.shadow = {k: v.cpu() for k, v in shadow.items()}

class EMAHelper:
    """Temporarily swap a module's weights and buffers for their EMA values."""

    def __init__(self, ema, module):
        self.ema = ema
        self.module = module
        self.backup_params = {}
        self.backup_buffers = {}

    def __enter__(self):
        for n, p in self.module.named_parameters():
            if p.requires_grad and n in self.ema.shadow:
                self.backup_params[n] = p.data.clone()
                p.data.copy_(self.ema.shadow[n].to(p.device, dtype=p.dtype))

        if self.ema.update_buffers:
            for n, b in self.module.named_buffers():
                key = f"buffer:{n}"
                if key in self.ema.shadow:
                    self.backup_buffers[n] = b.data.clone()
                    b.data.copy_(self.ema.shadow[key].to(b.device, dtype=b.dtype))

        return self.module

    def __exit__(self, *args):
        for n, p in self.module.named_parameters():
            if p.requires_grad and n in self.backup_params:
                p.data.copy_(self.backup_params[n])

        if self.ema.update_buffers:
            for n, b in self.module.named_buffers():
                if n in self.backup_buffers:
                    b.data.copy_(self.backup_buffers[n])
