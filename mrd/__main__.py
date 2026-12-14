"""MetricRemote Depth on ENRICH-Aerial. Run from the repository root.

python -m mrd prepare path/to/frames_manifest.csv
python -m mrd run nadir

Repeat the second command for left, right, forward and backward. The manifest
fields are listed in mrd.io.prepare. Each view contains six ten-frame strips.
Use a fresh MRD_WORK directory per experiment (default work). The pipeline
resumes sealed stages. Optical depth in metres is in predictions/metricremote_depth.
Source codes are 0 invalid, 1 triangulated, 3 global fallback and 4 local completion.

Use Python 3.11, CUDA PyTorch, torchvision, numpy, scipy, pandas, opencv-python,
and kornia 0.8.3. Install upstream dependencies separately. For the segmentation
and tracking environment set MRD_FRONTEND_PYTHON to a Python executable with
torch 2.11, OpenCV 4.13, transformers 5.12.1 and kornia 0.8.3. Other stages
use torch 2.9.1 and OpenCV 4.11. The current Python is the default for all stages.
MRD_ASSETS (default assets) contains sources/{RoMa,Depth-Anything-V2}
at revisions 77f8d68 and a561b84, and weights/ with the following assets
    segformer/  (nvidia/segformer-b0-finetuned-ade-512-512)
    loftr_outdoor.ckpt, roma_outdoor.pth, dinov2_vitl14_pretrain.pth,
    depth_anything_v2_vitl.pth
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .io import VIEWS, no_depth_GT, prepare


def main():
    steps = ["frontend", "camera", "matches", "stereo", "complete"]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cmds = parser.add_subparsers(dest="stage", required=True)
    cmds.add_parser("prepare").add_argument("manifest", type=Path)
    for stage in ["run", *steps]:
        cmds.add_parser(stage).add_argument("view", choices=VIEWS)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.manifest.resolve())
        return
    if args.stage == "run":
        for step in steps:
            python = (
                os.environ.get("MRD_FRONTEND_PYTHON", sys.executable)
                if step == "frontend"
                else sys.executable
            )
            subprocess.run([python, "-m", "mrd", step, args.view], check=True)
        return
    os.environ["MRD_VIEW"] = args.view
    import cv2
    import torch

    torch.set_num_threads(8 if args.stage == "matches" else 2)
    cv2.setNumThreads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    with no_depth_GT():
        if args.stage == "camera":
            from . import camera

            camera.run()
        elif args.stage == "frontend":
            from . import frontend

            frontend.run(args.view)
        else:
            from . import pipeline

            getattr(pipeline, args.stage)(args.view)


if __name__ == "__main__":
    main()
