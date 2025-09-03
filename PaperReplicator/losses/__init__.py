"""
Loss functions for FITMI Virtual Try-On System
"""

from .fitmi_losses import FITMILoss, PerceptualLoss, StyleLoss, HoleLoss, TVLoss

__all__ = [
    "FITMILoss",
    "PerceptualLoss", 
    "StyleLoss",
    "HoleLoss",
    "TVLoss"
]
