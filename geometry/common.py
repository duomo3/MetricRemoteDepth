from utils import *
from camera.common import load_cameras
from functools import lru_cache
import json

OUT = BASE
VARIANTS = ("shared",)


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = [root / "main.py", root / "utils.py"]
    for folder in ("core", "models", "camera", "geometry", "completion", "third_party"):
        paths.extend((root / folder).rglob("*.py"))
    return {str(p): sha(p) for p in paths}


def prepare():
    verified(BASE / "camera/inputs", "inputs.commit.json")
    return verified(BASE / "camera/joint_shared", "camera_predictions.commit.json")


def window_for(fid):
    rows = pd.read_csv(OUT / "camera/inputs/frame_windows.csv").set_index("frame_id")
    w = int(rows.loc[fid, "window"])
    windows = json.loads((OUT / "camera/inputs/windows.json").read_text())
    entry = next(x for x in windows if x["window"] == w)
    return w, entry["frame_ids"]


def cameras_for(fid, variant):
    w, ids = window_for(fid)
    root = OUT / "camera/joint_shared"
    if not (root / "cameras.npz").exists():
        reason = (
            json.loads((root / "failure.json").read_text()).get("reason", "rejected")
            if (root / "failure.json").exists()
            else "rejected"
        )
        raise ValueError("camera_solve_rejected: " + reason)
    all_ids, all_cams = load_cameras(root / "cameras.npz")
    indices = [all_ids.index(f) for f in ids]
    cams = [all_cams[i] for i in indices]
    with np.load(root / "background.npz", allow_pickle=False) as z:
        active = z["inliers"].astype(bool)
        frame_observations = int(
            np.count_nonzero(active & (z["view_ids"] == all_ids.index(fid)))
        )
        if frame_observations < 25:
            raise ValueError(
                "camera_insufficient_verified_background_observations: "
                + str(frame_observations)
            )
        use = np.isin(z["view_ids"], indices)
        counts = np.bincount(z["point_ids"][use], minlength=len(z["points"]))
        points = z["points"][counts >= 2].copy()
    return cams, points, ids, ids.index(fid), w


@lru_cache(maxsize=8)
def image(fid):
    row = frames().set_index("frame_id").loc[fid]
    p = Path(row.image_path)
    if sha(p) != row.image_sha256:
        raise ValueError("RGB SHA mismatch")
    im = cv2.imread(str(p))
    if im is None or im.shape[:2] != (4016, 6016):
        raise ValueError("Unexpected original image shape")
    return cv2.cvtColor(
        cv2.resize(im, (3008, 2008), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )
