"""Fresh official COLMAP GPS-prior self-calibration, no calibration/attitude/GT."""

import argparse
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from mrd.io import BASE, VIEWS, name, no_depth_GT, now, sha, verify, write
from mrd.io import frames as table

from .common import colmap, images_for, similarity


def run(view, smoke=False):
    cm = colmap()
    cv2.setNumThreads(2)
    data = table()
    data = data[data.camera_id.eq(view)]
    if smoke:
        data = data.iloc[:7]
    root = BASE / ("smoke/cameras" if smoke else "cameras/colmap") / view
    root.mkdir(parents=True, exist_ok=True)
    if (root / "camera_predictions.commit.json").exists():
        verify(root, "camera_predictions.commit.json")
        return
    images = images_for(view)
    # This copy is the only COLMAP image input; PNG encoding strips EXIF/calibration.
    by_image = {name(f) + ".png": f for f in data.frame_id}
    image_records = {}
    gps = {}
    started = time.perf_counter()
    with no_depth_GT():
        for row in data.itertuples():
            p = images / (name(row.frame_id) + ".png")
            image_records[p.name] = dict(original_sha256=row.image_sha256, stripped_sha256=sha(p))
            gps[p.name] = np.array([row.camera_e_m, row.camera_n_m, row.camera_u_m], float)
        write(
            root / "protocol.json",
            dict(
                created_at_utc=now(),
                method="COLMAP + Cartesian Position Priors",
                view=view,
                images=len(data),
                image_size=[3008, 2008],
                camera_model="SIMPLE_PINHOLE, shared within each connected reconstruction",
                numerical_K_supplied=False,
                recorded_attitude_used=False,
                GT_depth_used=False,
                EXIF_stripped=True,
                initial_focal="generic COLMAP 1.2 * max(width,height); refined from images",
                GPS_prior_stddev_m=1.0,
                GPS_centres_fixed=False,
                position_prior="official incremental mapping use_prior_position",
                disconnected_components="independently estimated; no focal borrowed between components or from our method",
                GPS_only_similarity_alignment_after_mapping=True,
                minimum_initial_triangulation_angle_deg=2.0,
                images_sha256=image_records,
                pycolmap=cm.__version__,
                has_cuda=cm.has_cuda,
                source_sha256={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
            ),
        )
        db = root / "database.db"
        if not db.exists():
            reader = cm.ImageReaderOptions()
            reader.camera_model = "SIMPLE_PINHOLE"
            reader.default_focal_length_factor = 1.2
            ex = cm.FeatureExtractionOptions()
            ex.max_image_size = 3008
            ex.num_threads = 4
            ex.sift.max_num_features = 8192
            ex.use_gpu = True
            ex.gpu_index = "0"
            cm.extract_features(
                db,
                images,
                image_names=list(gps),
                camera_mode=cm.CameraMode.SINGLE,
                reader_options=reader,
                extraction_options=ex,
                device=cm.Device.cuda,
            )
            with cm.Database.open(db) as database:
                for im in database.read_all_images():
                    prior = cm.PosePrior()
                    prior.corr_data_id = im.data_id
                    prior.position = gps[im.name]
                    prior.position_covariance = np.eye(3)
                    prior.coordinate_system = cm.PosePriorCoordinateSystem.CARTESIAN
                    database.write_pose_prior(prior)
            match = cm.FeatureMatchingOptions()
            match.num_threads = 4
            match.use_gpu = True
            match.gpu_index = "0"
            cm.match_exhaustive(db, matching_options=match, device=cm.Device.cuda)
        options = cm.IncrementalPipelineOptions()
        options.num_threads = 4
        options.random_seed = 42
        options.min_model_size = 3
        options.multiple_models = True
        options.use_prior_position = True
        options.mapper.init_min_tri_angle = 2.0
        options.ba_refine_focal_length = True
        options.ba_refine_extra_params = False
        options.mapper.abs_pose_refine_extra_params = False
        options.ba_refine_principal_point = False
        options.ba_refine_sensor_from_rig = False
        options.triangulation.ignore_two_view_tracks = False
        options.max_runtime_seconds = 600 if smoke else 3600
        sparse = root / "raw_sparse"
        sparse.mkdir(exist_ok=True)
        recs = cm.incremental_mapping(db, images, sparse, options=options)
        cameras = []
        components = []
        seen = set()
        # Select overlapping camera entries deterministically by model size, never by depth error.
        for key, rec in sorted(recs.items(), key=lambda item: (-item[1].num_reg_images(), item[0])):
            ims = [rec.images[i] for i in rec.reg_image_ids()]
            if len(ims) < 3:
                continue
            sources = np.stack([im.projection_center() for im in ims])
            targets = np.stack([gps[im.name] for im in ims])
            scale, rot, trans, alignment = similarity(sources, targets)
            rec.transform(cm.Sim3d(scale, cm.Rotation3d(rot), trans))
            dest = root / "metric_sparse" / str(key)
            dest.mkdir(parents=True, exist_ok=True)
            rec.write(dest)
            rec.write_text(dest)
            components.append(dict(id=int(key), images=len(ims), points=rec.num_points3D(), **alignment))
            for im in ims:
                if im.name in seen:
                    continue
                seen.add(im.name)
                camera = rec.cameras[im.camera_id]
                extr = np.asarray(im.cam_from_world().matrix())
                depths = []
                for point in im.points2D:
                    if point.has_point3D():
                        z = float((extr[:3, :3] @ rec.points3D[point.point3D_id].xyz + extr[:3, 3])[2])
                        if np.isfinite(z) and z > 0:
                            depths.append(z)
                if len(depths) < 5:
                    continue
                cameras.append(
                    dict(
                        frame_id=by_image[im.name],
                        image_name=im.name,
                        component=int(key),
                        K_colmap=camera.calibration_matrix().tolist(),
                        world_to_camera=extr.tolist(),
                        centre=im.projection_center().tolist(),
                        gps=gps[im.name].tolist(),
                        gps_residual_m=float(np.linalg.norm(im.projection_center() - gps[im.name])),
                        depth_min_m=float(np.quantile(depths, 0.01) * 0.8),
                        depth_max_m=float(np.quantile(depths, 0.99) * 1.2),
                        sparse_points=len(depths),
                    )
                )
        write(root / "estimated_cameras.json", dict(cameras=cameras, components=components))
        write(
            root / "result.json",
            dict(
                view=view,
                input_images=len(data),
                registered_images=len(cameras),
                components=components,
                status="success" if len(cameras) == len(data) else ("partial" if cameras else "rejected"),
                wall_s=time.perf_counter() - started,
            ),
        )
        # Canonical camera/metric model outputs sealed; mutable SQLite files are not prediction inputs downstream.
        files = [
            root / "protocol.json",
            root / "estimated_cameras.json",
            root / "result.json",
            *sorted((root / "metric_sparse").rglob("*")),
        ]
        write(
            root / "camera_predictions.commit.json",
            dict(
                created_at_utc=now(),
                depth_GT_accessed=False,
                files_sha256={str(p.relative_to(root)): sha(p) for p in files if p.is_file()},
            ),
        )
        print(
            "SFM_COMPLETE", view, len(cameras), len(data), round(time.perf_counter() - started, 2), flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("view", choices=VIEWS)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    try:
        run(a.view, a.smoke)
    except Exception:
        traceback.print_exc()
        raise
