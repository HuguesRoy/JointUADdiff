from __future__ import annotations

import copy
import logging
import lpips
import numpy as np
import torch
from tqdm import tqdm
from models.base import UADBasePredictor

log = logging.getLogger(__name__)


class Predictor(UADBasePredictor):

    def __init__(self, model: torch.nn.Module, predictor_config):
        self.model = model.model

        self.model.eval()
        self._init_config(predictor_config)
  

    def _init_config(self, predictor_config):
        self.seg_threshold = predictor_config.seg_threshold

    def to(self, device):
        self.device = device
        self.model.eval()
        return self

    @torch.no_grad()
    def predict(self, dict_ord):
     
        inputs = dict_ord["image"].to(self.device) 

        x_rec, _ = self.model(inputs)

        segmentation = (x_rec - inputs)**2 > self.seg_threshold
        
     
        dict_pred = {
            "reconstruction": x_rec,
            "anomaly_map": (x_rec - inputs)**2,
            "anomaly_seg": segmentation,
        }

        log.debug(
            f"[Predictor] Prediction complete for batch size {inputs.shape[0]}"
        )
        return dict_pred
