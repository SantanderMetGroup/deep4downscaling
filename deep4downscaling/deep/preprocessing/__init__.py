# SPDX-License-Identifier: MIT

"""
Model-side preprocessors of deep4downscaling.

``InputNormalizer`` (module ``normalizer``) applies the per-variable affine
normalization as a single vectorized in-place operation on the tensor, usually on
the GPU, instead of normalizing each sample on the CPU.

Author: Jorge Baño-Medina
"""

from deep4downscaling.deep.preprocessing.normalizer import InputNormalizer

__all__ = ["InputNormalizer"]
