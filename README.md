# Joint Continuous-Discrete Posterior Diffusion for Unsupervised Anomaly Detection

Joint pseudo-normal reconstruction and anomaly segmentation using a frozen
EDM denoiser, learned spatial uncertainty and a binary mask prior.

## Installation

```bash
conda env create -f environment.yml
conda activate sandwich
```

Python 3.11 is used. Install a PyTorch build compatible with your GPU and CUDA
environment. Optional preprocessing and alternate-model dependencies are in
`requirements-optional.txt`; the memory-mapped Gaussian workflow does not need them.

## Configure local paths

Run all commands from the repository root. Set these paths once:

```bash
export DATA_ROOT=/absolute/path/to/data
export CHECKPOINT_ROOT=/absolute/path/to/checkpoints
export OUTPUT_ROOT=/absolute/path/to/outputs
```

Defaults are `./data`, `./checkpoints` and `./outputs`. Inputs are configured
through YAML and can also be overridden on the command line, for example
`paths.train_cache=/path/to/train` or `paths.test_cache=/path/to/test`.
Datasets and pretrained weights are not included.

## Data format

The examples expect `train/`, `validation/` and `test/` under `DATA_ROOT`.
Each directory contains `images.npy`, a NumPy array with shape `[N, C, H, W]`,
and `info.json` with `{"shape": [N, C, H, W]}` using actual dimensions.
Use float32 images. The supplied architectures use one image channel.

The loaders do not normalize or register images. Preprocessing, orientation,
intensity normalization and resolution must match those used for training
the checkpoint. The release provides cache loaders, not a complete raw-data
preprocessing recipe for the published datasets.

For a configuration using `MemmapSliceDatasetSeg`, additionally supply
`masks.npy` and use `image_shape` and `mask_shape` in `info.json`.
The default inference configuration requires images only.

## Training

Train the EDM on normal images:

```bash
python src/train.py --config-path configs/experiments --config-name train_edm_brats
```

Then train the V3 spatial uncertainty network with the EDM frozen:

```bash
python src/train.py --config-path configs/experiments --config-name train_variance_brats
```

The second command expects the EDM checkpoint at `$CHECKPOINT_ROOT/edm.pt`.
Alternatively append `path_checkpoint=/path/to/edm/checkpoints/epoch_30.pt`.
If the EDM architecture differs from the bundled configuration, also supply
`path_model=/path/to/edm/.hydra/config.yaml` from its training run.
Both recipes use normal training/validation images, batch size 64,
AdamW with learning rate 0.0002, EMA, and at most 200 epochs.
Training outputs go to `$OUTPUT_ROOT/training/{edm,variance}/<timestamp>/`.

## Inference

Place compatible weights at `$CHECKPOINT_ROOT/edm.pt` and
`$CHECKPOINT_ROOT/variance.pt`, or override `frozen_checkpoint` and
`variance_checkpoint` in the command:

```bash
python src/test.py --config-path configs/experiments --config-name infer_gaussian
```

The defaults use the bundled BraTS architectures. For checkpoints trained
with different architectures, pass the saved configurations as
`frozen_config=/path/to/edm/.hydra/config.yaml` and
`variance_config=/path/to/variance/.hydra/config.yaml`.
The loader uses strict weight matching and applies EMA weights by default.

The selected Gaussian settings are $\tau_0=0.01$, $\tau_1=1$,
$\lambda_a=0$, $\lambda_p=3$, uncertainty coefficient 1,
start ratio 0.4 and 120 denoiser evaluations. The default batch size is 8;
override it with `dataloader.test_loader.batch_size=128` if memory allows.
Stochastic results can depend on batch size as well as the seed.

Outputs go to `$OUTPUT_ROOT/inference/gaussian/<timestamp>/`.
The saver writes tensors for every batch under `maps/batch_*/`, including
reconstructions, anomaly probabilities and binary segmentations.

To inspect any composed configuration without running the model, append
`--cfg job --resolve` to its command. `--config-path` is relative to the
Python entry point, so `configs/experiments` refers to `src/configs/experiments`.

## Source structure

```text
src/
├── base_models/   # Generative models and diffusion schedules
├── models/        # Spatial variance models and joint inference
├── configs/       # Complete portable example configurations
├── data/          # Datasets, preprocessing components and wrappers
├── trainers/      # Training loops
├── validators/    # Validation utilities
├── testers/       # Inference loops
├── metrics/       # Reconstruction and segmentation metrics
├── callbacks/     # Checkpoints and logging
├── utils/         # Strict checkpoint loading, EMA, saving and runtime
├── train.py       # Training entry point
└── test.py        # Inference entry point
```

## Models and inference


The diffusion anomaly-detection implementation is under:

```text
src/models/dps_uad/
├── model/       # Model definitions and learned spatial variance
└── predictor/   # Reconstruction and anomaly inference
```

### Model overview

The binary Gaussian model jointly estimates a pseudo-normal image and
an anomaly mask from an observed image. Its continuous image state and
discrete binary mask evolve together during approximate posterior sampling.

The method uses two learned components:

1. **EDM denoiser:** a diffusion model trained on normal images provides
   the clean-image estimate at each noise level.
2. **Spatial uncertainty network:** with the denoiser frozen, a second
   network learns a positive variance for each pixel from the noisy image
   and noise level. In `model_variance.py`, it is trained with a Gaussian
   negative log-likelihood using the denoiser's squared reconstruction
   error. This stage uses images without anomaly annotations.

During inference, two Gaussian observation models describe normal and
abnormal pixels. For observed intensity $y_i$, clean intensity $x_{0,i}$,
and anomaly indicator $m_i$:

$$
p(y_i \mid x_{0,i}, m_i=k)
= \mathcal{N}(y_i; x_{0,i}, \tau_k^2),
\qquad k\in\{0,1\},\quad 0<\tau_0<\tau_1.
$$

The broader abnormal likelihood allows larger deviations from the
pseudo-normal image. Learned clean-image uncertainty contributes to the
predictive variance as $c^2 r_{t,i}^2 + \tau_k^2$, where $c$ controls its
scale. Area and perimeter penalties regularize the anomaly mask, and
mean-field updates approximate its posterior probabilities. These
probabilities also guide the image reconstruction.

### Main inference parameters

These settings belong to `predictor.predictor_config` in the inference
configuration. The likelihood scales are standard deviations in the
normalized image intensity units.

| Parameter | Paper notation | Role |
| --- | --- | --- |
| `tau_in` | $\tau_0$ | Observation standard deviation for normal pixels. |
| `tau_out` | $\tau_1$ | Observation standard deviation for abnormal pixels; must exceed `tau_in`. |
| `lambda_area` | $\lambda_a$ | Penalizes the total abnormal area. |
| `lambda_perimeter` | $\lambda_p$ | Penalizes mask boundaries, encouraging spatial coherence. |
| `num_steps` | — | Number of denoiser evaluations, including the final evaluation. |
| `mean_field_sweeps` | — | Maximum number of mask-probability update sweeps per inference step. |

For `model_variance.py`, set
`predictor.predictor_config.variance_condition_on_reconstruction=false`:
this network takes the noisy image and noise level as inputs.

### Returned outputs

| Output key | Meaning |
| --- | --- |
| `reconstruction` | Approximate conditional mean of the pseudo-normal image. |
| `anomaly_probability` | Estimated abnormal probability at each pixel. |
| `anomaly_seg` | Probability map thresholded at 0.5. |
| `anomaly_map` | Squared difference between the observation and reconstruction. |
| `residual_map` | Absolute difference between the observation and reconstruction. |
| `image_sample`, `binary_mask` | Sampled image and binary mask from the joint inference procedure. |



The main implementations are:

- [Diffusion model](src/base_models/models/sde/model.py) and
  [noise schedule](src/base_models/models/sde/var_schedule/var_schedule.py).
- [Learned spatial variance](src/models/dps_uad/model/model_variance_3.py).
- [Joint Gaussian image–mask predictor](src/models/dps_uad/predictor/predictor_binary_gauss_rt.py).

Pretrained inference requires compatible checkpoints and their
corresponding model configurations. Preserve the architecture,
noise schedule and normalization used during training.
