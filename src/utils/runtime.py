"""Runtime device selection for training, testing, and validation."""

import copy
from collections.abc import MutableMapping, MutableSequence

import torch


def runtime_device(cfg, distributed_info=None):
    """Resolve the device from distributed state, config, or local hardware."""
    if distributed_info is not None and distributed_info.get("device") is not None:
        return str(distributed_info["device"])
    configured = cfg.get("device")
    if configured is not None:
        return str(configured)
    return "cuda" if torch.cuda.is_available() else "cpu"


def with_runtime_device(cfg_node, device):
    """Copy a config subtree and set every existing device field to ``device``."""
    copied = copy.deepcopy(cfg_node)

    def visit(node):
        if isinstance(node, MutableMapping):
            if "device" in node:
                node["device"] = device
            for value in node.values():
                visit(value)
        elif isinstance(node, MutableSequence):
            for value in node:
                visit(value)

    visit(copied)
    return copied
