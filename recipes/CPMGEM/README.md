# CPMGEM

Direct-generation diffusion model based on a continuous-time sub-VP SDE (Addison et al.),
using `CPMGEMTrainer` and `CPMGEMDownscaler`.

| File | Command | Purpose |
| --- | --- | --- |
| `train.yaml` | `d4p-train train.yaml` | Train the conditioned SongUNet score network (`sqrt` + `minmax_neg1_1` on pr) |
| `inference.yaml` | `d4p-downscale inference.yaml` | Sample an ensemble of downscaled fields with the reverse SDE |

Copy this folder into your project as `<output_dir>/CPMGEM/`, set `output_dir` and the data
paths, and run the commands from inside it. Training and sampling need a GPU in practice.
See [`../README.md`](../README.md) for the run directory layout.
