# SPDX-License-Identifier: MIT

"""
Loss functions for deep4production, organized by family.

Submodules
----------
standard : MaeLoss, MseLoss, QuantisedMSELoss, WeightedMseLoss, DWAWeightedMseLoss
nll : NLLGaussianLoss, NLLBerGammaLoss
asym : Asym
crps : CRPSSpectralLoss
diffusion : WeightedDenoisingScoreMatchingLoss
classification : BinaryCrossEntropyLoss, BernoulliFocalLoss

All classes are re-exported here so that ``module: deep4production.deep.loss``
in YAML recipes resolves every loss by its class name.

Author: Jorge Baño-Medina
"""

from deep4production.deep.loss.asym import Asym
from deep4production.deep.loss.classification import (
    BernoulliFocalLoss,
    BinaryCrossEntropyLoss,
)
from deep4production.deep.loss.crps import CRPSSpectralLoss
from deep4production.deep.loss.diffusion import WeightedDenoisingScoreMatchingLoss
from deep4production.deep.loss.nll import NLLBerGammaLoss, NLLGaussianLoss
from deep4production.deep.loss.standard import (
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
    "CRPSSpectralLoss",
    "WeightedDenoisingScoreMatchingLoss",
    "BinaryCrossEntropyLoss",
    "BernoulliFocalLoss",
]
