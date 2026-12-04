# SPDX-License-Identifier: MIT

"""
Convolutional neural networks for statistical downscaling: DeepESD, its
stochastic variant NoisyDeepESD and the DeepESD-based cGAN discriminator.

``DeepESD`` is imported from its module, ``deep4downscaling.deep.models.cnn.deepesd``.
It is not re-exported here because importing the class ``DeepESD`` into this
package would shadow the submodule of the same name, which recipes reference as a
module path. ``NoisyDeepESD`` (``cnn.noisy_deepesd``) and ``DeepESDDiscriminator``
(``cnn.discriminator``) do not share a name with their modules and are exported.

Author: Jorge Baño-Medina
"""

from deep4downscaling.deep.models.cnn.discriminator import DeepESDDiscriminator
from deep4downscaling.deep.models.cnn.noisy_deepesd import NoisyDeepESD

__all__ = [
    "NoisyDeepESD",
    "DeepESDDiscriminator",
]
