# Reconstruct a moving object

The example uses the Carrot preset. Run it from the repository root after [installation](installation.md). Use a fresh output path for each run.

## Prepare the observations

Use one synchronized RGB image, foreground mask and calibrated camera per frame. Frame zero is the release state. Its depth fixes the metric scale. The supplied presets cover frames 0–24 at 30 Hz and use depth supervision only at frame zero.

```text
data/carrot/
├── scene/
│   ├── metadata.json
│   ├── cameras.json
│   ├── rgb/
│   │   ├── frame_000000/000000.png
│   │   ├── frame_000001/000001.png
│   │   └── …
│   ├── masks/
│   │   ├── frame_000000/000000.png
│   │   ├── frame_000001/000001.png
│   │   └── …
│   └── depth/
│       └── frame_000000/000000.npy
└── asset/                          # Created by PBS initialization
```

Use `{}` for `metadata.json` when there is no additional metadata. In `cameras.json`, provide a list with one entry per frame. The numeric values below illustrate the format. Replace them with the actual calibration.

```json
[
  {
    "camera_id": "frame_000000",
    "width": 1024,
    "height": 768,
    "K": [[900, 0, 512], [0, 900, 384], [0, 0, 1]],
    "w2c": [[1, 0, 0, 0], [0, 0, -1, 2], [0, 1, 0, 3], [0, 0, 0, 1]]
  }
]
```

- **Camera** — `w2c` maps homogeneous world coordinates to an OpenCV camera with positive Z forward, X right and Y down. Use undistorted images and pixel intrinsics `K` at the saved resolution. Update intrinsics for any crop or resize.
- **RGB and mask** — Save RGB as 8-bit three-channel PNG and mask as 8-bit grayscale PNG with white foreground. Supply unpremultiplied RGB. The loader applies the mask once before computing the image loss.
- **Depth** — Save camera-space Z in meters as a floating-point NumPy array of shape `[H,W]`. Use zero for invalid pixels. Additional depth maps at the corresponding frame paths enable per-frame evaluation.
- **Scene** — Use a common right-handed, Z-up world in meters. Set the time step, gravity, contact plane, friction, grid bounds and material in the YAML for the capture. Carrot uses a plane at 0.8 m, friction 0.5 and vertical gravity of −9.81 m/s². Its bounds are specific to that trajectory.

## Generate and align the prior

Run ImageDream and LGM in the [prior environment](installation.md#optional-first-frame-prior). The four generated views provide a shape prior. All measured input at this stage comes from the first frame.

```bash
python scripts/predict_object_gaussians.py \
  --scene data/carrot/scene --camera-id frame_000000 \
  --upstream external/lgm --imagedream "$IMAGEDREAM_DIR" \
  --checkpoint "$LGM_CHECKPOINT" --seed 2 --diffusion-steps 30 \
  --prompt 'a single whole carrot, one continuous elongated tapered solid body, smooth closed surface, without leaves, without cuts, isolated on white background' \
  --negative-prompt 'cut, sliced, hollow, broken, split, multiple objects, black background' \
  --output outputs/carrot_prior
```

Switch back to the reconstruction environment. Keep `report.json` beside `normalized_gaussians.npz` for the prior camera calibration. Fit a similarity transform to the observed silhouette and visible depth.

```bash
python scripts/register_object_prior.py \
  --gaussians outputs/carrot_prior/normalized_gaussians.npz \
  --scene data/carrot/scene --camera-id frame_000000 \
  --steps 150 --output outputs/carrot_registered
```

Compare `registered_alpha.png` with `initial_mask.png` and inspect `report.json` before simulation. The hidden surface remains an estimate. If you already have object-only Gaussians in metric world coordinates, start at the next step. Accepted formats are a PIDG PLY with log scales, opacity logits and wxyz quaternions, or an activated NPZ with `xyz0 [G,3]`, positive-definite `cov0 [G,3,3]`, `opacity [G,1]` and `color [G,3]`.

## Initialize material points

Construct a solid from the Gaussian opacity field, relax the samples with PBS and bind visual Gaussians to eight-neighbor material clusters. The opacity threshold controls geometry. The material density in kg/m³ converts reference volumes into masses.

```bash
python scripts/build_pbs_material.py \
  --gaussians outputs/carrot_registered/gaussians.npz \
  --particle-spacing 0.03 --voxel-size 0.01 --occupancy-threshold 0.2 \
  --physical-support-std 0.005 --closing-radius 0.02 --largest-component \
  --density 1050 --iterations 200 --output data/carrot/asset
```

Keep `asset.npz`, `volume.npz` and `report.json` together. For a different object, match `--density` to `material.rho` in its [configuration](../configs). Read spacing, voxel size, threshold and iterations from `particle_refinement`. Set the three solid options only if listed in `volume_options`.

## Adaptive sampling

The [Section 4.5 rule](../src/representation/reference_diagnostics.py) monitors two discrepancies during the fit. Each has its own counter. A value at or below the threshold resets that counter.

| Measurement | Cadence | Trigger |
| --- | ---: | --- |
| 90th percentile of the absolute relative change in kernel number density since stage initialization | Every 20 updates | Above 0.20 twice consecutively |
| Absolute difference between occupied and discretized volumes divided by the larger volume | Every 80 updates | Above 0.10 twice consecutively |

Either counter can trigger PBS after the global 50-update warm-up and at least 80 updates in the current stage. The trainer rebuilds the domain between rollouts, runs 200 PBS relaxation iterations and assigns each particle an equal share of the new reference volume. Density stays fixed. Rebinding preserves Gaussian reference centers before any support projection. Appearance and release velocity carry forward. The new particle positions start with fresh Adam moments, and both counters reset. Every rollout starts at release with fixed particle identities, masses and volumes.

Image gradients drive visual refinement independently. Newly split or cloned Gaussians bind to the current material clusters. Inspect `diagnostics.csv` for measurements and `events.jsonl` for resampling events.

## Fit the object

Start from the PBS asset you just built. The optimizer fits the reference geometry, release velocity and appearance to your sequence. The repository does not include fitted MoSt-GS models.

```bash
python scripts/refine_dynamic_gaussians.py \
  --scene data/carrot/scene --asset data/carrot/asset \
  --config configs/carrot.yaml \
  --build-directory build/pidg --output outputs/carrot
```

The trainer writes the effective configuration, seed, command and metrics to `outputs/carrot/`. The fitted reference Gaussians, material points and bindings are in `final_asset/asset.npz`.

## Recover internal stress

This optional step uses the native MPM trajectory from your own [evaluation](../scripts/evaluate_reconstructed_bread.py). Set `--states` to the resulting `native_mpm.npz` and use the configuration from the same fit.

```bash
python scripts/recover_stress.py \
  --config outputs/carrot/config.yaml --states path/to/native_mpm.npz \
  --output outputs/carrot_stress
```

The script evaluates the constitutive law on the native total deformation gradient `F` of each particle. It computes the von Mises scalar from the deviatoric Cauchy tensor before volume averaging. For `T` frames and `N` material points, `stress.npz` contains `cauchy_pa [T,N,3,3]`, `von_mises_pa [T,N]` and `mean_pa [T]` together with timestamps and particle IDs. Stress is in pascals.

For quantitative evaluation, optionally add `--reference path/to/mean_pa.npy` with one volume-mean reference value in pascals per timestamp, including release. The script writes correlation, scale, aligned and unscaled relative errors to `metrics.json`. Reference stresses enter evaluation only. Multiply the reported relative errors by 100 to express them as percentages.

[Back to MoSt-GS](../README.md) · [Installation](installation.md)
