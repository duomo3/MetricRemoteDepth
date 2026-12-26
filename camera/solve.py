from . import windows, joint
from .common import OUT, verified
import json


def run():
    windows.prepare()
    verified(OUT / "inputs", "inputs.commit.json")
    for w in json.loads((OUT / "inputs/windows.json").read_text()):
        windows.run_window(w["window"], "multistart")
    joint.run("joint_shared")
    verified(OUT / "joint_shared", "camera_predictions.commit.json")
