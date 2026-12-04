# models

## Convolutional networks

::: deep4downscaling.deep.models.cnn.deepesd
    options:
      members:
        - DeepESD

## U-Nets

::: deep4downscaling.deep.models.unet.unet
    options:
      members:
        - UNet

::: deep4downscaling.deep.models.unet.song_unet
    options:
      members:
        - SongUNet

::: deep4downscaling.deep.models.unet.padding
    options:
      members:
        - ReflectPadder
        - build_padder

## Diffusion models

::: deep4downscaling.deep.models.diffusion.edm_precond
    options:
      members:
        - EDMPrecond
        - build_edm_model

::: deep4downscaling.deep.models.diffusion.patching

## Shared building blocks

::: deep4downscaling.deep.models.blocks
