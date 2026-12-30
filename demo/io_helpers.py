"""Prepare uploads and collect the standalone pipeline's sealed outputs."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

ENU = ["camera_e_m", "camera_n_m", "camera_u_m"]
WGS84 = ["latitude_deg", "longitude_deg", "ellipsoid_height_m"]
COMMON = ["image_path", "run_id", "index_in_run"]
IMAGE_SIZE = (6016, 4016)


def local_enu(geodetic):
    latitude, longitude, height = geodetic.T
    if not np.isfinite(geodetic).all() or (abs(latitude) > 90).any() or (abs(longitude) > 180).any():
        raise ValueError("Use finite WGS84 coordinates in degrees and ellipsoid heights in metres.")
    lat, lon = np.deg2rad([latitude, longitude])
    eccentricity_squared = 6.6943799901413165e-3
    radius = 6378137 / np.sqrt(1 - eccentricity_squared * np.sin(lat)**2)
    xyz = np.stack([(radius + height) * np.cos(lat) * np.cos(lon),
                    (radius + height) * np.cos(lat) * np.sin(lon),
                    (radius * (1 - eccentricity_squared) + height) * np.sin(lat)], axis=1)
    p, q = lat[0], lon[0]
    rotation = np.array([[-np.sin(q), np.cos(q), 0],
                         [-np.sin(p)*np.cos(q), -np.sin(p)*np.sin(q), np.cos(p)],
                         [np.cos(p)*np.cos(q), np.cos(p)*np.sin(q), np.sin(p)]])
    return (xyz - xyz[0]) @ rotation.T


def prepare(job, files, csv_bytes):
    table = pd.read_csv(io.BytesIO(csv_bytes), dtype={k: str for k in COMMON[:2]}, keep_default_na=False)
    if table.empty or set(table) not in (set(COMMON + ENU), set(COMMON + WGS84)):
        raise ValueError("Use the ENU or WGS84 CSV template.")
    uploads = {f.name: f for f in files}
    names = table.image_path.tolist()
    if len(uploads) != len(files) or len(set(names)) != len(names) or set(names) != set(uploads):
        raise ValueError("CSV filenames must match the uploaded images one to one.")
    table["index_in_run"] = pd.to_numeric(table.index_in_run)
    if not np.isfinite(table.index_in_run).all() or table.run_id.str.strip().eq("").any():
        raise ValueError("Each row needs a strip ID and a finite frame index.")
    for _, group in table.groupby("run_id"):
        if len(group) < 7 or not group.index_in_run.is_unique:
            raise ValueError("Each flight strip needs at least seven images with unique indices.")
    if WGS84[0] in table:
        table[ENU] = local_enu(table[WGS84].to_numpy(float))
    if not np.isfinite(table[ENU].to_numpy(float)).all():
        raise ValueError("All position coordinates must be finite.")
    # Use generated local filenames to keep uploads inside the job directory.
    (job / "images").mkdir()
    for i, name in enumerate(names):
        upload = uploads[name]
        upload.seek(0)
        with Image.open(upload) as image:
            if image.size != IMAGE_SIZE or image.format not in {"JPEG", "PNG", "TIFF"}:
                raise ValueError(f"{name}: use a 6016 × 4016 JPEG, PNG or TIFF.")
            image.verify()
        suffix = {"JPEG": ".jpg", "PNG": ".png", "TIFF": ".tif"}[image.format]
        relative = f"images/{i:06d}{suffix}"
        (job / relative).write_bytes(upload.getbuffer())
        table.loc[i, "image_path"] = relative
    csv_path = job / "gps.csv"
    table[COMMON + ENU].to_csv(csv_path, index=False)
    return csv_path, dict(zip(table.image_path.map(lambda s: Path(s).name), names))


def collect(job, originals):
    result = job / "result"
    table = pd.read_csv(result / "frames.csv")
    index = []
    archive = job / "depth_maps.zip"
    if not (result / "predictions.commit.json").is_file():
        raise ValueError("The inference run did not produce its prediction seal.")
    with ZipFile(archive, "w") as zip_file:
        for row in table.itertuples():
            folder = result / "completion" / "shared" / row.frame_id
            record = json.loads((folder / "frame_result.json").read_text())
            product = folder / "depth.npz"
            with np.load(product, allow_pickle=False) as arrays:
                valid_pixels = int(np.count_nonzero(arrays["valid_mask"]))
                total_pixels = arrays["valid_mask"].size
            index.append(dict(frame_id=row.frame_id, image=originals[Path(row.image_path).name],
                              status=record["status"], reason=record.get("reason") or "",
                              valid_pixels=valid_pixels, coverage_pct=100 * valid_pixels / total_pixels))
            if valid_pixels:
                zip_file.write(product, f"depth/{row.frame_id}.npz")
        zip_file.writestr("frames.csv", pd.DataFrame(index).to_csv(index=False))
    return index, archive
