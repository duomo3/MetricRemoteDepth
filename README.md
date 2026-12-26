# MetricRemote Depth — standalone inference

MetricRemote Depth estimates **optical-axis depth in metres** from UAV imagery and 3D camera positions. The output grid is 3008 × 2008 pixels. Depth measures distance along the camera's forward axis, which differs from elevation and radial range.

Use [main.py](main.py) for a single camera batch. The [ENRICH-Aerial benchmark](BENCHMARK.md) uses the separate mrd package and baselines with their own manifests and output layout.

## How it works

| Stage | Operation |
|---|---|
| [Frontend](models/frontend.py) | Select road and sidewalk candidates with SegFormer. Use LoFTR to initialize bidirectional KLT tracking and filter correspondences with epipolar geometry. |
| [Camera recovery](camera/joint.py) | Initialize from seven-frame windows. Estimate one focal length per physical camera across the input batch (60 same-view images in the benchmark). Bundle adjustment fixes GPS centres and optimizes orientations and background points with soft focal, orientation and temporal constraints. |
| [Matching](models/roma.py) | Within a **seven-frame window** on one flight strip, select up to four references per target. Run full-frame RoMa in both directions. |
| [Stereo](geometry/depth.py) | Check photometric similarity, uniqueness and forward–backward consistency. Triangulate and fuse depths by reference consensus. |
| [Completion](completion/run.py) | Align Depth Anything V2 Large relative inverse depth to geometric observations. Propagate local log-scale corrections across RGB and depth-guided neighbourhoods. Fill holes only. |

The method assumes a static background, fixed zoom, centred principal point, square pixels and zero distortion. It uses no supplied focal length, recorded attitude or reference depth. Calibration is offline and windows may include future frames.


## Installation

Use Linux, Python 3.11 and an NVIDIA GPU. Install a CUDA build of PyTorch and matching torchvision before installing the remaining dependencies. Run from the repository root.

```bash
sha256sum -c SHA256SUMS
python -m pip install -r requirements.txt
bash download_weights.sh ../weights
```

The script requires curl and sha256sum. It checks each file against [weights.sha256](weights.sha256). For offline use, supply those files at the listed paths. If Conda loads an incompatible system C++ runtime, try `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"`. Use standard Python execution with assertions enabled.

## Input and prediction

Copy [examples/gps.csv](examples/gps.csv) and replace the illustrative paths and coordinates with your own. Images and weights are external. Use 6016 × 4016 images from one physical camera and one viewing direction. Each strip needs at least seven overlapping frames. Use unique image paths relative to the CSV, unique numeric indices per strip and camera centres in one local east-north-up coordinate system in metres. Supply only the six listed columns.

Choose one of `nadir`, `left`, `right`, `forward` or `backward`. Frames are sorted by strip ID and numeric index. The first command requests the fourth frame while calibrating on the entire batch. Each run needs a fresh output directory. Allow approximately 120 MB per cached image pair plus depth products.

```bash
python main.py --csv ../gps.csv --view nadir --weights ../weights --output ../trial --frame 3
python main.py --csv ../gps.csv --view nadir --weights ../weights --output ../batch
```

## Inspect a prediction

See `frames.csv` for the frame mapping and `camera/joint_shared/cameras.npz` for camera parameters at input resolution. The geometric observations and completed maps are stored separately.

```python
import numpy as np

with np.load("../trial/completion/shared/f000003/depth.npz", allow_pickle=False) as z:
    depth = z["depth_optical_m"]
    print(depth.shape, z["valid_mask"].sum(), (z["depth_source"] == 1).sum())
```

Source codes indicate invalid (0), geometric observation (1), global fallback (3) or local correction (4). The original depth, confidence and support counts are in `geometry/shared/f000003/geometry.npz`. Inspect each frame's status and reason in `frame_result.json`. A sealed run can include rejected frames. Verify the digests recorded in `predictions.commit.json` and its linked manifests before evaluating against held-out reference data.

## Third-party components

The repository includes inference code from [RoMa](third_party/RoMa_official/LICENSE) and [Depth Anything V2](third_party/DepthAnythingV2/LICENSE). Model weights have separate terms, including non-commercial restrictions for [Depth Anything V2 Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large). See [download_weights.sh](download_weights.sh) for sources.
