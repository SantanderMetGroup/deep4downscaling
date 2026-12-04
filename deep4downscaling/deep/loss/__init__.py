# SPDX-License-Identifier: MIT

"""
Loss functions for deep4downscaling, organized by family.

Submodules
----------
standard : MaeLoss, MseLoss, QuantisedMSELoss, WeightedMseLoss, DWAWeightedMseLoss
nll : NLLGaussianLoss, NLLBerGammaLoss
asym : Asym
crps : CRPSLoss, CRPSSpectralLoss
diffusion : WeightedDenoisingScoreMatchingLoss
classification : BinaryCrossEntropyLoss, BernoulliFocalLoss

All classes are re-exported here so that ``module: deep4downscaling.deep.loss``
in YAML recipes resolves every loss by its class name.

Author: Jorge Baño-Medina
"""

from deep4downscaling.deep.loss.asym import Asym
from deep4downscaling.deep.loss.classification import (
    BernoulliFocalLoss,
    BinaryCrossEntropyLoss,
)
from deep4downscaling.deep.loss.crps import CRPSLoss, CRPSSpectralLoss
from deep4downscaling.deep.loss.diffusion import WeightedDenoisingScoreMatchingLoss
from deep4downscaling.deep.loss.nll import NLLBerGammaLoss, NLLGaussianLoss
from deep4downscaling.deep.loss.standard import (
    DWAWeightedMseLoss,
    MaeLoss,
    MseLoss,
    QuantisedMSELoss,
    WeightedMseLoss,
)

__all__ = [
    "MaeLoss",
    "MseLoss",
    "QuantisedMSELoss",
    "WeightedMseLoss",
    "DWAWeightedMseLoss",
    "NLLGaussianLoss",
    "NLLBerGammaLoss",
    "Asym",
    "CRPSLoss",
    "CRPSSpectralLoss",
    "WeightedDenoisingScoreMatchingLoss",
    "BinaryCrossEntropyLoss",
    "BernoulliFocalLoss",
]
