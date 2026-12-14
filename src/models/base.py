from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any, Dict, Mapping

import torch.nn as nn
from torch.nn.modules.module import _IncompatibleKeys
from interfaces.outputs import normalize_prediction_output, normalize_step_output


class UADBaseModel(nn.Module, ABC):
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


class UADAdversarialBaseModel(nn.Module, ABC):
    """Abstract base class for adversarial UAD models."""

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
    def train_step_generator(self, dict_ord: Dict[str, Any]):
        raise NotImplementedError

    @abstractmethod
    def train_step_discriminator(self, dict_ord: Dict[str, Any]):
        raise NotImplementedError


UADModelBase = UADBaseModel
UADAdversarialModelBase = UADAdversarialBaseModel


class UADBasePredictor(ABC):
    """Abstract base class for UAD inference-time predictors."""

    @abstractmethod
    def predict(self, dict_ord: Dict[str, Any]):
        raise NotImplementedError

    @abstractmethod
    def to(self, device: str):
        raise NotImplementedError

    def set_params(self, **kwargs):
        """Optional runtime parameter update hook used by validator sweeps."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def standardize_prediction_output(
        self,
        output: Any,
        *,
        batch: Mapping[str, Any] | None = None,
    ):
        return normalize_prediction_output(
            output,
            batch=batch,
            context=f"{self.__class__.__name__}.predict",
        )

    def benchmark_step(self, dict_ord: Dict[str, Any], **kwargs):
        try:
            output = self.predict(dict_ord, **kwargs)
        except TypeError as exc:
            if kwargs:
                raise TypeError(
                    f"{self.__class__.__name__}.predict does not accept these "
                    f"benchmark kwargs: {sorted(kwargs)}"
                ) from exc
            raise
        return self.standardize_prediction_output(output, batch=dict_ord)


UADPredictorBase = UADBasePredictor


class UADLatentBaseModel(UADBaseModel):
    """
    Base class for UAD models that use a frozen latent encoder-decoder.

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



class UADFrozenBaseModel(UADBaseModel):
    """
    Base class for UAD models that use a frozen latent model.

    The frozen model is kept in eval mode and excluded from this model's
    state_dict. It must be provided externally when the model is instantiated.
    """

    def __init__(self, frozen_model: nn.Module):
        super().__init__()

        self.frozen_model = frozen_model
        self.frozen_model.eval()

        for p in self.frozen_model.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.frozen_model.eval()
        return self

    def state_dict(self, *args, **kwargs) -> OrderedDict[str, Any]:
        state = super().state_dict(*args, **kwargs)

        return OrderedDict(
            (k, v)
            for k, v in state.items()
            if not k.startswith("frozen_model.")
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
                if not k.startswith("frozen_model.")
            ]

            unexpected = list(result.unexpected_keys)

            if missing or unexpected:
                raise RuntimeError(
                    "Error loading state_dict.\n"
                    f"Missing keys: {missing}\n"
                    f"Unexpected keys: {unexpected}"
                )

        return result