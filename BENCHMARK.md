# MetricRemote Depth — ENRICH-Aerial benchmark

MetricRemote Depth estimates **optical-axis depth in metres** from UAV imagery and 3D camera positions. The output grid is 3008 × 2008 pixels. Depth measures distance along the camera's forward axis, which differs from elevation and radial range.

This repository contains the [main pipeline](mrd/__main__.py) and [comparison methods](baselines/). Data, pretrained weights, upstream repositories and experiment outputs are external.

## How it works

| Stage | Operation |
|---|---|
| [Frontend](mrd/frontend.py) | Select road and sidewalk candidates with SegFormer. Use LoFTR to initialize bidirectional KLT tracking and filter correspondences with epipolar geometry. |
| [Camera recovery](mrd/camera.py) | Initialize from seven-frame windows. Estimate one focal length per physical camera across **60 same-view images**. Bundle adjustment fixes GPS centres and optimizes orientations and background points with soft focal, orientation and temporal constraints. |
| [Matching](mrd/roma.py) | Within a **seven-frame window** on one flight strip, select up to four references per target. Run full-frame RoMa in both directions. |
| [Stereo](mrd/stereo.py) | Check photometric similarity, uniqueness and forward–backward consistency. Triangulate and fuse depths by reference consensus. |
| [Completion](mrd/completion.py) | Align Depth Anything V2 Large relative inverse depth to geometric observations. Propagate local log-scale corrections across RGB and depth-guided neighbourhoods. Fill holes only. |

The method assumes a static background, fixed zoom, centred principal point, square pixels and zero distortion. It uses no supplied focal length, recorded attitude or reference depth. Calibration is offline and windows may include future frames.

## Setup

Run commands from the repository root on Linux with an NVIDIA GPU. Use Python 3.11, CUDA-enabled PyTorch, matching torchvision, NumPy, SciPy, pandas, OpenCV and Kornia 0.8.3. Install the dependencies of the upstream models you use.

| Environment | Reference versions |
|---|---|
| Main | PyTorch 2.9.1, OpenCV 4.11 |
| Segmentation and tracking | PyTorch 2.11, OpenCV 4.13, Transformers 5.12.1 |

Set `MRD_FRONTEND_PYTHON` to the second environment's Python executable for `mrd run`. If unset, all stages use the current interpreter. For a standalone frontend run, invoke that interpreter directly.

Place [RoMa](https://github.com/Parskatt/RoMa) at revision `77f8d68` and [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) at `a561b84` under the asset root. Use the official checkpoints and the complete SegFormer model directory.

```text
assets/
├── sources/
│   ├── RoMa/
│   └── Depth-Anything-V2/
└── weights/
    ├── segformer/                  # nvidia/segformer-b0-finetuned-ade-512-512
    ├── loftr_outdoor.ckpt
    ├── roma_outdoor.pth
    ├── dinov2_vitl14_pretrain.pth
    └── depth_anything_v2_vitl.pth
```

## Run on ENRICH-Aerial

The [manifest reader](mrd/io.py) expects **300 original 6016 × 4016 images** across five views, with six ten-frame strips per view. Even a single-view run requires the full manifest. Use these CSV columns.

```csv
frame_id,camera_id,run_id,index_in_run,image_path,image_sha256,camera_e_m,camera_n_m,camera_u_m
```

Use a unique frame ID, the viewing direction as `camera_id`, a strip ID as `run_id`, and indices 0–9 within each strip. Paths may be absolute or relative to the CSV. Supply SHA-256 hashes of the original files and camera centres in one local ENU coordinate system in metres.

```bash
export MRD_ASSETS="$PWD/assets"
export MRD_WORK="$PWD/work"
export MRD_FRONTEND_PYTHON="/path/to/frontend/bin/python"

python -m mrd prepare /path/to/frames_manifest.csv
for view in nadir left right forward backward; do
    python -m mrd run "$view" || exit 1
done
```

Run `prepare` once per fresh workspace. To resume, repeat the affected `run` command. To inspect an individual stage, use commands such as `python -m mrd stereo nadir` after its prerequisites finish. Choose a new workspace when changing inputs, code or weights.

### Outputs

Paths are relative to `MRD_WORK`. For a frame such as `ENRICH-Aerial:04_nadir`, the output directory name is `04_nadir`.

| File | Contents |
|---|---|
| `cameras/shared/<view>/joint_shared/cameras.npz` | Estimated camera parameters after a successful solve |
| `geometry/<frame>/geometry.npz` | Observed depth, validity mask, confidence and reference count |
| `predictions/metricremote_depth/<frame>/depth.npz` | Final depth, validity mask and per-pixel source |

Read `depth_optical_m`, `valid_mask` and `depth_source` from the final file. Source codes are **0** invalid, **1** triangulated, **3** global model fallback and **4** locally corrected model estimate. Every positive finite geometric observation is preserved bitwise. Use `depth_source == 1` to report geometric coverage separately from completed coverage.

## Comparisons

The [learned adapters](baselines/learned.py) list required source revisions and checkpoint paths. Run each method in its own process, for example `python -m baselines.learned da3_metric`. Add `--smoke` for a quick check.

| Inputs | Method IDs |
|---|---|
| Single image and documented camera intrinsics | `unidepth_v2`, `metric3d_v2`, `da3_metric`, `moge2`, `moge2_aerial` |
| Seven images and GPS scale alignment | `vggt_position`, `da3_large11_position` |

The single-image adapter uses DA3METRIC-LARGE. The multi-view adapter uses DA3-LARGE-1.1.

For stereo comparisons, follow the [MVS dependency notes](baselines/common.py). The example below runs three backends with two camera sources. Repeat for each view.

```bash
view=nadir
python -m baselines.sfm "$view"
for backend in patchmatch openmvs mvsformer; do
    python -m "baselines.$backend" colmap "$view"
    python -m "baselines.$backend" fixed "$view"
done
```

The `colmap` runs estimate cameras independently with GPS priors. The `fixed` runs reuse MetricRemote Depth cameras and isolate backend performance. They require the main camera stage to have completed.

## Evaluation

After all 300 predictions for each selected method are sealed, supply a separate label directory containing `manifest.csv` with `frame_id,label_path,label_sha256`. Each label NPZ must contain `depth_optical_m` and `valid_mask` on the working grid.

```bash
python -m baselines.evaluate /path/to/labels metricremote_depth da3_metric
```

The [evaluator](baselines/evaluate.py) verifies prediction hashes before reading labels. It writes overall, per-view and per-image CSVs under `$MRD_WORK/evaluation/`. Use prediction directory names as method IDs. Compare errors on both each method's valid pixels and the common intersection. Coverage uses all valid reference pixels, including those in frames without predictions.

ENRICH-Aerial was used during development. These comparisons describe same-scene performance. Generalization requires a separate held-out evaluation.
