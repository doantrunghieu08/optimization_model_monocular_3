"""fusion.method=kineo: Kineo's calibrated triangulation of the two cameras, as a precomputed baseline.

Kineo runs in its own environment (kineo_baseline.py) and writes one npz per ordered camera pair, with every person
in the MASTER camera frame, in meters. This step only replaces camera1 (and camera1_face) with the person's joints,
like the other sequence methods, so the mono columns, frames, masks and metrics are exactly those of the others.

Kineo triangulates the 17 COCO keypoints: camera1 holds the 12 body joints and camera1_face the 5 face points. The
other SMPL joints (pelvis, neck, hands, ...) do not exist for it; the evaluator scores COCO-17.
"""
from pathlib import Path

import numpy as np

COCO17 = ("nose", "left_eye", "right_eye", "left_ear", "right_ear",
          "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
N_FACE = 5


def fuse_kineo(source_frame_ids, method_cfg):
    """(camera1 per frame, camera1_face per frame, diagnostics) for the pose-export frames, given their GVHMR
    source frame ids. Fails when a frame has no 3D: dropping it would score Kineo on other frames than the rest."""
    path = method_cfg.get("pred_path")
    if not path or not Path(str(path)).is_file():
        raise FileNotFoundError(f"Kineo result not found: {path} (see the .log next to it if Kineo was run)")
    master, slave = method_cfg["expect_master"], method_cfg["expect_slave"]
    with np.load(str(path), allow_pickle=False) as z:
        cams = [str(c) for c in z["camera_names"]]
        if str(z["reference_camera"]) != master or sorted(cams) != sorted([master, slave]):
            raise ValueError(f"{path}: made for cameras {cams} with reference {z['reference_camera']}, "
                             f"expected Master {master} and Slave {slave}")
        if z["scores"].shape[-1] != len(COCO17):
            raise ValueError(f"{path}: {z['scores'].shape[-1]} keypoints per person, expected COCO-17")
        scale = float(z["metric_scale"])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{path}: no metric scale ({scale}); Kineo needs GVHMR's 3D results to set it")
        track_map = z["subject_track_map"].astype(str)[[cams.index(master), cams.index(slave)]]
        frame_row = {int(f): i for i, f in enumerate(z["frame_ids"])}
        joints = z["keypoints_3d_ref_cam_metric"].astype(float)
        # Kineo writes zeros for a joint it could not triangulate.
        has_3d = np.isfinite(joints).all(axis=(2, 3)) & ~(z["keypoints_3d_world"] == 0).all(axis=3).any(axis=2)

    chosen = {}   # source frame id -> (row, subject)
    for t in method_cfg["expect_tracks"]:
        found = np.flatnonzero(track_map[0] == t["master"])
        if len(found) != 1 or track_map[1, found[0]] != t["slave"]:
            got = [f"{a or '-'}<->{b or '-'}" for a, b in track_map.T]
            raise ValueError(f"{path}: Kineo paired the tracks {got} ({master}<->{slave}), the comparison "
                             f"{t['master']}<->{t['slave']}: not made from the same association file")
        # Only where both cameras have the track: Kineo also writes a (meaningless) point seen by one camera.
        for f in t["frames"]:
            if f in frame_row and has_3d[frame_row[f], found[0]]:
                chosen.setdefault(int(f), (frame_row[f], int(found[0])))
    missing = [int(f) for f in source_frame_ids if int(f) not in chosen]
    if missing:
        raise RuntimeError(f"{path}: no Kineo 3D for {len(missing)} of {len(source_frame_ids)} frames "
                           f"(first: {missing[:5]})")

    fused, faces = [], []
    for f in source_frame_ids:
        pose = joints[chosen[int(f)]]
        named = [(n, [float(x) for x in pose[j]]) for j, n in enumerate(COCO17)]
        faces.append(dict(named[:N_FACE]))
        fused.append(dict(named[N_FACE:]))
    return fused, faces, {"mode": "kineo", "frames": len(fused), "pred_path": str(path), "metric_scale": scale,
                          "revision": method_cfg.get("revision"),
                          "tracks": [[t["master"], t["slave"]] for t in method_cfg["expect_tracks"]]}
