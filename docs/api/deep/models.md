# models

## Convolutional networks

::: deep4production.deep.models.cnn.deepesd
    options:
      members:
        - DeepESD

::: deep4production.deep.models.cnn.smhi_cnn
    options:
      members:
        - SMHICNN

## U-Nets

::: deep4production.deep.models.unet.unet
    options:
      members:
        - UNet

::: deep4production.deep.models.unet.song_unet
    options:
      members:
        - SongUNet

::: deep4production.deep.models.unet.padding
    options:
      members:
        - ReflectPadder
        - build_padder

## Graph neural networks

::: deep4production.deep.models.gnn.gnn4cd
    options:
      members:
        - GNN4CD
        - build_graph

## Diffusion models

::: deep4production.deep.models.diffusion.edm_precond
    options:
      members:
        - EDMPrecond
        - build_edm_model

::: deep4production.deep.models.diffusion.patching

## Shared building blocks

::: deep4production.deep.models.blocks
