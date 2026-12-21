"""Runtime reproducibility and memory management."""

import gc
import random

import numpy as np


def seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    import torch

    torch.manual_seed(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def release() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
