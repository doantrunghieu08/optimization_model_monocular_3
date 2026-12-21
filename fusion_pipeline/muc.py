"""fusion.method=muc: MUC (Mixture of Uncalibrated Cameras, AAAI'25) as a precomputed baseline.

MUC needs RGB crops, a GPU and its own conda env, so it does not run inside the evaluator: the MUC stage
(muc_baseline/jobs.py + muc_baseline/infer.py) writes one npz per ordered pair (person, master, slave)
with the fused body as the evaluator's 21 SMPL joints + 5 COCO face points in the MASTER camera frame,
keyed by GVHMR source frame id. This step only replaces camera1 (and camera1_face) with that file, like
the other sequence methods, so the mono columns, frames, masks and metrics are exactly those of the
other methods.

fusion.muc keys: pred_path (set per pair by run_method_comparison.py --muc-pred); the rest (model tag
read from the npz) only enters the protocol hash.
"""
import json
from pathlib import Path

import numpy as np


def load_muc_pair(path):
    with np.load(str(path), allow_pickle=False) as z:
        return {
            "frame_ids": z["frame_ids"].astype(int),
            "joints": z["joints"].astype(float),
            "joint_names": [str(n) for n in z["joint_names"]],
            "face": z["face"].astype(float),
            "face_names": [str(n) for n in z["face_names"]],
            "meta": json.loads(str(z["meta"])),
        }


def fuse_muc(source_frame_ids, method_cfg, expected_names=None):
    """(camera1 per frame, camera1_face per frame, diagnostics) for the pose-export frames, given their
    GVHMR source frame ids (metadata source_frame_indices.camera1). Fails when a frame is missing."""
    path = method_cfg.get("pred_path")
    if not path or not Path(str(path)).is_file():
        raise FileNotFoundError(f"MUC prediction not found: {path}. Run the MUC stage first "
                                "(run_muc_compare.py, or muc_baseline/infer.py on a GPU pod).")
    data = load_muc_pair(path)
    names = data["joint_names"]
    if expected_names is not None and set(names) != set(expected_names):
        raise ValueError(f"MUC joints {sorted(names)} differ from the pose export joints {sorted(expected_names)}")
    meta = data["meta"]
    for key in ("person", "master", "slave", "slave_tracks"):   # slave_tracks: association.method=track_assoc only
        want = method_cfg.get(f"expect_{key}")
        if want is not None and str(meta.get(key)) != str(want):
            raise ValueError(f"{path}: {key}={meta.get(key)!r}, expected {want!r} (wrong pair file)")
    index = {int(f): i for i, f in enumerate(data["frame_ids"])}
    missing = [int(f) for f in source_frame_ids if int(f) not in index]
    if missing:
        raise RuntimeError(f"MUC prediction {path} lacks {len(missing)} of {len(source_frame_ids)} frames "
                           f"(first: {missing[:5]}); rerun the MUC stage for this pair")
    rows = [index[int(f)] for f in source_frame_ids]
    joints, face = data["joints"][rows], data["face"][rows]
    if not (np.isfinite(joints).all() and np.isfinite(face).all()):
        raise ValueError(f"MUC prediction {path} has non-finite joints")
    fused = [{n: [float(x) for x in joints[t, j]] for j, n in enumerate(names)} for t in range(len(rows))]
    faces = [{n: [float(x) for x in face[t, j]] for j, n in enumerate(data["face_names"])} for t in range(len(rows))]
    diag = {"frames": len(rows), "pred_path": str(path),
            "model": meta.get("model"), "revision": meta.get("revision"),
            "views_own_box_frames": meta.get("own_box_frames")}
    return fused, faces, diag
