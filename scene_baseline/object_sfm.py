"""Per-object structure from motion: masked COLMAP gives a camera-from-object pose per frame.

Settings follow the batch_117 masked COLMAP run (eroded masks, fixed pinhole intrinsics,
exhaustive SIFT matching, incremental mapping); the object frame scale is unknown.
"""
from pathlib import Path

import numpy as np


def register(rgb, mask, K, workdir, *, threads=4):
    """Return ({frame: (R cam_from_obj, t cam_from_obj)}, report); empty dict when COLMAP fails."""
    import cv2
    import pycolmap as colmap

    workdir = Path(workdir)
    n, h, w = mask.shape
    report = dict(method='masked COLMAP SIFT exhaustive incremental, fixed pinhole intrinsics',
                  workdir=str(workdir))
    try:
        workdir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        report['error'] = 'workdir exists'
        return {}, report
    images, masks = workdir/'images', workdir/'masks'
    images.mkdir()
    masks.mkdir()
    size = max(3, int(round(9*min(h, w)/480)) | 1)
    kernel = np.ones((size, size), np.uint8)
    rgb8 = np.clip(np.rint(np.asarray(rgb)*255), 0, 255).astype(np.uint8)
    used = 0
    for t in range(n):
        valid = cv2.erode(mask[t].astype('uint8'), kernel)
        if valid.sum() < 64:
            continue
        name = f'{t:03}.png'
        cv2.imwrite(str(images/name), cv2.cvtColor(rgb8[t], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(masks/(name+'.png')), valid*255)
        used += 1
    report.update(erosion_px=size, exported_frames=used)
    if used < 5:
        report['error'] = 'too few masked frames'
        return {}, report
    Km = np.median(np.asarray(K), axis=0)
    try:
        database = workdir/'matches.db'
        reader = colmap.ImageReaderOptions()
        reader.mask_path = str(masks)
        # COLMAP pixel centres sit at .5; the SceneGenerator raster puts them at 0.
        reader.camera_params = ','.join(str(x) for x in [Km[0, 0], Km[1, 1], Km[0, 2]+.5, Km[1, 2]+.5])
        extraction = colmap.FeatureExtractionOptions()
        extraction.num_threads = threads
        colmap.extract_features(str(database), str(images), camera_mode=colmap.CameraMode.SINGLE,
                                camera_model='PINHOLE', reader_options=reader,
                                extraction_options=extraction, device=colmap.Device.cpu)
        matching = colmap.FeatureMatchingOptions()
        matching.num_threads = threads
        colmap.match_exhaustive(str(database), matching_options=matching, device=colmap.Device.cpu)
        models = workdir/'models'
        models.mkdir()
        options = colmap.IncrementalPipelineOptions()
        options.num_threads = threads
        options.multiple_models = True
        options.min_model_size = 5
        options.min_num_matches = 15
        options.mapper.init_min_num_inliers = 24
        options.mapper.init_min_tri_angle = 5
        options.mapper.abs_pose_min_num_inliers = 15
        options.mapper.abs_pose_max_error = 5
        options.mapper.filter_max_reproj_error = 4
        options.ba_refine_focal_length = False
        options.ba_refine_principal_point = False
        options.ba_refine_extra_params = False
        reconstructions = colmap.incremental_mapping(str(database), str(images), str(models), options)
    except Exception as error:  # COLMAP failure falls back to landmark interpolation
        report['error'] = f'{type(error).__name__}: {error}'
        return {}, report
    if not reconstructions:
        report['error'] = 'no model'
        return {}, report
    best = max(reconstructions.values(), key=lambda model: model.num_reg_images())
    poses = {}
    for image in best.images.values():
        if hasattr(image, 'has_pose') and not image.has_pose:
            continue
        pose = image.cam_from_world
        pose = pose() if callable(pose) else pose
        poses[int(Path(image.name).stem)] = (np.asarray(pose.rotation.matrix(), float),
                                            np.asarray(pose.translation, float))
    report.update(models=len(reconstructions), registered_frames=sorted(poses),
                  points=int(best.num_points3D()),
                  mean_reprojection_px=float(best.compute_mean_reprojection_error()))
    return poses, report


def chordal_mean(rotations):
    u, _, vt = np.linalg.svd(np.sum(rotations, axis=0))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt


def align(poses, c2w, frames, bases, roots):
    """Fit the constant object basis Q and (u, scale) from key frames; return per-frame rot/center."""
    reg = [i for i, t in enumerate(frames) if int(t) in poses]
    if len(reg) < 2:
        return None
    R = {t: c2w[t, :3, :3] @ poses[t][0] for t in poses}
    Q = chordal_mean(np.stack([R[int(frames[i])].T @ bases[i] for i in reg]))
    spread = [np.degrees(np.arccos(np.clip((np.trace((R[int(frames[i])].T @ bases[i]).T @ Q)-1)/2, -1, 1)))
              for i in reg]
    # root_t = c2wR_t (R_t u + s t_t) + c2wp_t  ->  c2wR_t R_t u + s c2wR_t t_t = root_t - c2wp_t
    A = np.concatenate([np.c_[R[int(frames[i])], c2w[int(frames[i]), :3, :3] @ poses[int(frames[i])][1]]
                        for i in reg])
    b = np.concatenate([roots[i] - c2w[int(frames[i]), :3, 3] for i in reg])
    solution = np.linalg.lstsq(A, b, rcond=None)[0]
    u, s = solution[:3], solution[3]
    rot = {t: R[t] @ Q for t in poses}
    center = {t: c2w[t, :3, :3] @ (poses[t][0] @ u + s*poses[t][1]) + c2w[t, :3, 3] for t in poses}
    return dict(rot=rot, center=center, spread_deg=spread, scale=float(s))
