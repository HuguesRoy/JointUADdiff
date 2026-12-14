import torch
from typing import Dict, Optional

class BaseWrapper:
    def __call__(self, batch: Dict) -> Dict:
        raise NotImplementedError


class BratsDataWrapper(BaseWrapper):
    def __init__(self,
        device: str,
        image_key: str = "image",
        mask_key: Optional[str] = None,
        seg_key: Optional[str] = None,
        label_key: Optional[str] = None,
        seg_threshold = 0,
        mode_threshold = "greater"
    ):

        self.device = device
        self.image_key = image_key
        self.mask_key = mask_key
        self.seg_key = seg_key
        self.label_key = label_key

        self.seg_threshold = seg_threshold
        self.mode_threshold = mode_threshold

    def __call__(self, batch: Dict) -> Dict:
        output = {}

        # Required image

        try:
            output["image"] = batch[self.image_key].to(self.device)
        except KeyError:
            raise KeyError(
                f"Expected image key '{self.image_key}' in batch, but not found."
            )

        # Optional mask
        output["mask"] = (
            batch[self.mask_key].to(self.device)
            if self.mask_key and self.mask_key in batch
            else None
        )

        # Optional segmentation

        if self.seg_key and self.seg_key in batch:
            seg = batch[self.seg_key]

            if self.mode_threshold == "greater":
                seg_mask = (seg > self.seg_threshold).to(torch.int8)
            else:
                seg_mask = (seg < self.seg_threshold).to(torch.int8)

            output["seg"] = seg.to(self.device)          # keep original segmentation
            output["seg_mask"] = seg_mask.to(self.device)  # threshold mask
        else:
            output["seg"] = None
            output["seg_mask"] = None

        # Optional label
        output["label"] = (
            batch[self.label_key].to(self.device)
            if self.label_key and self.label_key in batch
            else None
        )

        return output

class ClinicaDLWrapper:
    """
    Configurable wrapper for ClinicaDL dataset batches.
    Maps dataset keys (user-defined) to a normalized dict with:
        - x: image tensor
        - mask: brainmask tensor (optional, else None)
        - seg: segmentation tensor (optional, else None)
        - label: label tensor (optional, else None)
        - participant_id, session_id: metadata (kept as-is)

    Example:
        wrapper = ClinicaDLWrapper(
            device="cuda",
            image_key="t1_linear",
            mask_key="brainmask",
            seg_key="segmentation",
            label_key="label",
        )
    """

    def __init__(
        self,
        device: str,
        image_key: str = "image",
        mask_key: Optional[str] = None,
        seg_key: Optional[str] = None,
        label_key: Optional[str] = None,
        seg_threshold = 0,
        mode_threshold = "greater"
    ):
        self.device = device
        self.image_key = image_key
        self.mask_key = mask_key
        self.seg_key = seg_key
        self.label_key = label_key

        self.seg_threshold = seg_threshold
        self.mode_threshold = mode_threshold

    def __call__(self, batch: Dict) -> Dict:
        output = {}

        # Required image

        try:
            output["image"] = batch.get_field(self.image_key).to(self.device)
        except KeyError:
            raise KeyError(
                f"Expected image key '{self.image_key}' in batch, but not found."
            )

        # Optional mask
        output["mask"] = (
            batch.get_field(self.mask_key).to(self.device)
            if self.mask_key
            else None
        )

        # Optional segmentation
        if self.seg_key:
            seg = batch.get_field(self.seg_key)

            if self.mode_threshold == "greater":
                seg_mask = (seg > self.seg_threshold).to(torch.int8)
            else:
                seg_mask = (seg < self.seg_threshold).to(torch.int8)

            output["seg"] = seg.to(self.device)          # keep original segmentation
            output["seg_mask"] = seg_mask.to(self.device)  # threshold mask
        else:
            output["seg"] = None
            output["seg_mask"] = None

        # Optional label
        output["label"] = (
            batch.get_field(self.label_key).to(self.device)
            if self.label_key
            else None
        )

        # Metadata (not moved to device)
        for meta_key in ["participant_id", "session_id"]:
            if meta_key in batch:
                output[meta_key] = batch[meta_key]

        return output


class TransformVQVAEWrapper(BaseWrapper):
    def __init__(self, base_wrapper: BaseWrapper, transform):
        self.base_wrapper = base_wrapper
        self.transform = transform
        self.transform.eval()

    def __call__(self, batch):
        data = self.base_wrapper(batch)
        with torch.no_grad():
            embeddings = self.transform.encoder(data["image"])
            data["image"] = self.transform.quantizer(embeddings)["quantized_st"]
        return data


class TransformWrapper(BaseWrapper):
    def __init__(self, base_wrapper: BaseWrapper, transform):
        self.base_wrapper = base_wrapper
        self.transform = transform

    def __call__(self, batch):
        data = self.base_wrapper(batch)
        with torch.no_grad():
            data["image"] = self.transform(data["image"])
        return data



class MVTecDataWrapper(BaseWrapper):
    def __init__(self,
        device: str,
        image: bool = True,
        seg: bool = False,
        label = False,
    ):

        self.device = device
        self.image = image
        self.seg = seg
        self.label = label

    def __call__(self, batch) -> Dict:
        output = {}

        # Required image
        if self.image:
            output["image"] = batch[0].to(self.device)
        else:
            output["image"] = None

        # Optional mask
        if self.seg:
            output["seg_mask"] = (
                batch[1].to(self.device) if self.seg else None
            )

        # Optional label
        output["label"] = (
                batch[1].to(self.device) if self.label else None
            )

        return output

from typing import Dict, Optional

import torch


class DefaultDataWrapper(BaseWrapper):
    def __init__(
        self,
        device: str,
        image_key: str = "image",
        mask_key: Optional[str] = None,
        seg_key: Optional[str] = None,
        label_key: Optional[str] = None,
        seg_binary: bool = False,
        seg_threshold: float = 0.0,
        mode_threshold: str = "greater",
    ):
        self.device = device

        self.image_key = image_key
        self.mask_key = mask_key
        self.seg_key = seg_key
        self.label_key = label_key

        self.seg_binary = seg_binary
        self.seg_threshold = seg_threshold
        self.mode_threshold = mode_threshold

        if mode_threshold not in {"greater", "less"}:
            raise ValueError(
                f"Unknown mode_threshold='{mode_threshold}'. "
                "Expected 'greater' or 'less'."
            )

    def __call__(self, batch: Dict) -> Dict:
        output = {}

        # ---------------------------------------------------------
        # Required image
        # ---------------------------------------------------------
        try:
            output["image"] = batch[self.image_key].to(self.device)
        except KeyError:
            raise KeyError(
                f"Expected image key '{self.image_key}' in batch, but not found."
            )

        # ---------------------------------------------------------
        # Optional mask
        # ---------------------------------------------------------
        output["mask"] = (
            batch[self.mask_key].to(self.device)
            if self.mask_key and self.mask_key in batch
            else None
        )

        # ---------------------------------------------------------
        # Optional segmentation
        # ---------------------------------------------------------
        if self.seg_key and self.seg_key in batch:
            seg = batch[self.seg_key]

            # Preserve original segmentation
            output["seg"] = seg.to(self.device)

            if self.seg_binary:
                # Segmentation is already a binary mask.
                seg_mask = seg.to(torch.int8)

            else:
                # Continuous or multilabel segmentation:
                # convert it to a binary mask using the threshold.
                if self.mode_threshold == "greater":
                    seg_mask = seg > self.seg_threshold
                else:  # mode_threshold == "less"
                    seg_mask = seg < self.seg_threshold

                seg_mask = seg_mask.to(torch.int8)

            output["seg_mask"] = seg_mask.to(self.device)

        else:
            output["seg"] = None
            output["seg_mask"] = None

        # ---------------------------------------------------------
        # Optional label
        # ---------------------------------------------------------
        output["label"] = (
            batch[self.label_key].to(self.device)
            if self.label_key and self.label_key in batch
            else None
        )

        return output