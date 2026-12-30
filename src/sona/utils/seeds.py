"""Seed every random number generator that is installed."""

from __future__ import annotations

import importlib.util
import os
import random


def set_seed(seed: int) -> dict[str, bool]:
    """Seed Python, and NumPy / PyTorch when they are installed.

    Returns which libraries were seeded, so a run can log it.
    """
    seeded = {"python": True, "numpy": False, "torch": False}
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if importlib.util.find_spec("numpy") is not None:
        import numpy

        numpy.random.seed(seed)
        seeded["numpy"] = True

    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        seeded["torch"] = True

    return seeded
