# models

## Convolutional networks

::: deep4downscaling.deep.models.cnn.deepesd
    options:
      members:
        - DeepESD

::: deep4downscaling.deep.models.cnn.noisy_deepesd
    options:
      members:
        - NoisyDeepESD

::: deep4downscaling.deep.models.cnn.discriminator
    options:
      members:
        - DeepESDDiscriminator

## Vision Transformers

::: deep4downscaling.deep.models.vit.downvit
    options:
      members:
        - DownViT

::: deep4downscaling.deep.models.vit.blocks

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
