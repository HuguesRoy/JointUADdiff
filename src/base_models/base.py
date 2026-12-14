from __future__ import annotations
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any, Dict, Mapping

import torch
from torch import nn
from torch.nn.modules.module import _IncompatibleKeys
from interfaces.outputs import normalize_step_output

class BaseModel(nn.Module, ABC):
    """Abstract base class for trainable UAD models."""

    def forward(self, dict_ord: Dict[str, Any]):
        return self.train_step(dict_ord)

    def validation_step(self, dict_ord: Dict[str, Any]):
        return self.train_step(dict_ord)

    def standardize_step_output(self, output: Any, *, loss_key: str = "loss"):
        return normalize_step_output(
            output,
            loss_key=loss_key,
            context=f"{self.__class__.__name__}.step",
        )

    @abstractmethod
    def train_step(self, dict_ord: Dict[str, Any]):
        """Run one training step and return a scalar loss or a loss dict."""
        raise NotImplementedError


class AdversarialBaseModel(nn.Module, ABC):
    """Abstract base class for adversarial UAD models."""

    def __init__(
        self,
        discriminator: nn.Module,
        save_discriminator: bool = True,
    ) -> None:
        super().__init__()

        self.discriminator = discriminator
        self.save_discriminator = save_discriminator

    def forward(
        self,
        dict_ord: Dict[str, Any],
        step: str = "generator",
        use_discriminator: bool = True,
    ):
        if step == "generator":
            try:
                return self.train_step_generator(
                    dict_ord,
                    use_discriminator=use_discriminator,
                )
            except TypeError as exc:
                if "use_discriminator" not in str(exc):
                    raise
                return self.train_step_generator(dict_ord)
        if step == "discriminator":
            return self.train_step_discriminator(dict_ord)
        raise ValueError(f"Unknown adversarial forward step: {step}")

    @abstractmethod
    def train_step_generator(
        self,
        dict_ord: Dict[str, Any],
        use_discriminator: bool = True,
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def train_step_discriminator(
        self,
        dict_ord: Dict[str, Any],
    ) -> Any:
        raise NotImplementedError

    def state_dict(self, *args: Any, **kwargs: Any) -> OrderedDict[str, Any]:
        state = super().state_dict(*args, **kwargs)

        if self.save_discriminator:
            return state

        return OrderedDict(
            (k, v)
            for k, v in state.items()
            if not k.startswith("discriminator.")
        )

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
    ) -> _IncompatibleKeys:
        result = super().load_state_dict(state_dict, strict=False)

        if strict:
            missing = [
                k for k in result.missing_keys
                if not k.startswith("discriminator.")
            ]

            unexpected = list(result.unexpected_keys)

            if missing or unexpected:
                raise RuntimeError(
                    "Error loading state_dict.\n"
                    f"Missing keys: {missing}\n"
                    f"Unexpected keys: {unexpected}"
                )

        return result



class LatentBaseModel(BaseModel):
    """
    Base class for models that use a frozen latent encoder-decoder.

    The encoder-decoder is kept in eval mode and excluded from this model's
    state_dict. It must be provided externally when the model is instantiated.
    """

    def __init__(self, encoder_decoder: nn.Module):
        super().__init__()

        self.encoder_decoder = encoder_decoder
        self.encoder_decoder.eval()

        for p in self.encoder_decoder.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder_decoder.eval()
        return self

    def state_dict(self, *args, **kwargs) -> OrderedDict[str, Any]:
        state = super().state_dict(*args, **kwargs)

        return OrderedDict(
            (k, v)
            for k, v in state.items()
            if not k.startswith("encoder_decoder.")
        )

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
    ) -> _IncompatibleKeys:
        result = super().load_state_dict(state_dict, strict=False)

        if strict:
            missing = [
                k for k in result.missing_keys
                if not k.startswith("encoder_decoder.")
            ]

            unexpected = list(result.unexpected_keys)

            if missing or unexpected:
                raise RuntimeError(
                    "Error loading state_dict.\n"
                    f"Missing keys: {missing}\n"
                    f"Unexpected keys: {unexpected}"
                )

        return result
