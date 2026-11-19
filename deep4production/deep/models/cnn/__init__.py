# SPDX-License-Identifier: MIT

"""
Convolutional neural networks for statistical downscaling.

The models are imported from their modules, ``deep4production.deep.models.cnn.deepesd``
and ``deep4production.deep.models.cnn.smhi_cnn``. They are not re-exported here
because importing the class ``DeepESD`` into this package would shadow the
submodule of the same name, which recipes reference as a module path.

Author: Jorge Baño-Medina
"""
