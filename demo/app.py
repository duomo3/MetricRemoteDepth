"""Run with streamlit from the MetricRemote Depth repository root."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from io_helpers import collect, prepare

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="MetricRemote Depth", layout="wide")
st.title("MetricRemote Depth")
st.write("Estimate metric optical-axis depth from overlapping UAV images and camera positions.")
st.info("Run on a local CUDA workstation. Upload at least seven ordered 6016 × 4016 images per flight strip, from one physical camera at fixed zoom and one viewing direction.")

images = st.file_uploader("UAV images", type=["jpg", "jpeg", "png", "tif", "tiff"], accept_multiple_files=True)
csv_file = st.file_uploader("Camera positions CSV", type=["csv"])
left, right = st.columns(2)
left.download_button("ENU CSV example", (ROOT / "examples/gps.csv").read_bytes(), "gps_enu.csv")
right.download_button("WGS84 CSV header", b"image_path,run_id,index_in_run,latitude_deg,longitude_deg,ellipsoid_height_m\n", "gps_wgs84.csv")
view = st.selectbox("Viewing direction", ["nadir", "left", "right", "forward", "backward"])
weights = Path(os.environ.get("MRD_DEMO_WEIGHTS", str(ROOT / "weights"))).expanduser().resolve()

if st.button("Run depth estimation", type="primary", disabled=not images or csv_file is None):
    if "job" in st.session_state:
        st.session_state.job.cleanup()
        del st.session_state.job
    st.session_state.pop("products", None)
    job = tempfile.TemporaryDirectory(prefix="mrd-demo-", dir=os.environ.get("MRD_DEMO_WORK"))
    st.session_state.job = job
    path = Path(job.name)
    try:
        import torch
        if not torch.cuda.is_available():
            raise ValueError("PyTorch cannot access a CUDA GPU.")
        missing = [entry.split()[1] for entry in (ROOT / "weights.sha256").read_text().splitlines()
                   if not (weights / entry.split()[1]).is_file()]
        if missing:
            raise ValueError(f"Missing checkpoints in {weights}. Run bash download_weights.sh weights.")
        csv_path, mapping = prepare(path, images, csv_file.getvalue())
        st.caption(f"Temporary working disk has {shutil.disk_usage(path).free / 2**30:.1f} GiB available.")
        with st.status("Estimating depth", expanded=True) as progress:
            with (path / "run.log").open("w", encoding="utf-8") as log:
                cmd = [sys.executable, "-B", str(ROOT / "main.py"), "--csv", str(csv_path),
                       "--view", view, "--weights", str(weights), "--output", str(path / "result")]
                with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
                    for line in proc.stdout:
                        log.write(line)
                        if line.startswith("MetricRemote Depth "):
                            progress.write(line.strip())
                    if proc.wait():
                        raise RuntimeError("Inference stopped. See the run log.")
            st.session_state.products = collect(path, mapping)
            progress.update(label="Finished", state="complete")
    except (ValueError, RuntimeError, OSError) as error:
        st.error(str(error))
        if (path / "run.log").is_file():
            st.download_button("Download run log", (path / "run.log").read_bytes(), "run.log")

if "products" in st.session_state:
    index, archive = st.session_state.products
    accepted = {f"{r['image']} ({r['frame_id']})": r for r in index if r["valid_pixels"]}
    st.write(f"Depth available for {len(accepted)} of {len(index)} frames.")
    st.dataframe(index, hide_index=True)
    with archive.open("rb") as file:
        st.download_button("Download depth maps and frame summary", file, "depth_maps.zip",
                           mime="application/zip")
    if accepted:
        label = st.selectbox("Preview frame", list(accepted))
        fid = accepted[label]["frame_id"]
        with np.load(archive.parent / "result" / "completion" / "shared" / fid / "depth.npz",
                     allow_pickle=False) as product:
            values = product["depth_optical_m"][::4, ::4]
            valid = product["valid_mask"][::4, ::4]
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        rendered = ax.imshow(np.where(valid, values, np.nan), cmap="viridis")
        ax.set_axis_off()
        fig.colorbar(rendered, ax=ax, label="Optical-axis depth (m)")
        st.pyplot(fig)
        plt.close(fig)
