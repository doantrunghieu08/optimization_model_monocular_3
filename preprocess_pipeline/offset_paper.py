from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
import io
from typing import Optional

import numpy as np
import smplx
import torch
from scipy.spatial.distance import cdist
from compat import load_joblib_compat, resolve_person_payload
from keypoints_map import load_keypoints3d_map


def load_pkl_data(file_path, target_person=None):
    person_data = resolve_person_payload(
        load_joblib_compat(file_path),
        pkl_path=file_path,
        target_person=target_person,
        include_verts=False,
    )
    if person_data is None:
        raise ValueError(f"Cannot parse payload from {file_path}")
    for key in ("pose", "betas"):
        if key not in person_data:
            raise KeyError(f"Missing key '{key}' in {file_path}")
    return person_data


def _extract_first_frame_id(person_data: dict) -> Optional[int]:
    total = int(np.asarray(person_data["pose"]).shape[0])
    if total == 0:
        return None
    if person_data.get("frame_ids") is not None:
        fids = np.asarray(person_data["frame_ids"]).astype(int).reshape(-1)
        if fids.shape[0] == total:
            return int(fids[0])
    tracking = person_data.get("tracking_results_for_reproj")
    if isinstance(tracking, dict) and "frame_id" in tracking:
        fids = np.asarray(tracking["frame_id"]).astype(int).reshape(-1)
        if fids.shape[0] == total:
            return int(fids[0])
    return None


def resolve_direct_frame_id_offset(pkl1_path, pkl2_path, target_person=None) -> Optional[int]:
    # ponytail: pose_pipeline overrides DTW offset whenever both cameras carry frame_ids; compute directly in O(1)
    cam1 = load_pkl_data(str(pkl1_path), target_person=target_person)
    cam2 = load_pkl_data(str(pkl2_path), target_person=target_person)
    f1, f2 = _extract_first_frame_id(cam1), _extract_first_frame_id(cam2)
    return (f1 - f2) if (f1 is not None and f2 is not None) else None


def get_canonical_joints_3d(model, person_data, regressor_path, map_path):
    pose = np.asarray(person_data["pose"], dtype=np.float32)
    betas = np.asarray(person_data["betas"], dtype=np.float32)
    t = pose.shape[0]
    if betas.ndim == 1:
        betas = np.tile(betas, (t, 1))
    pose_t = torch.as_tensor(np.ascontiguousarray(pose), dtype=torch.float32)
    betas_t = torch.as_tensor(np.ascontiguousarray(betas), dtype=torch.float32)
    global_orient = torch.zeros((t, 3), dtype=torch.float32)
    transl = torch.zeros((t, 3), dtype=torch.float32)
    with torch.no_grad():
        output = model(
            betas=betas_t,
            global_orient=global_orient,
            body_pose=pose_t[:, 3:],
            transl=transl,
        )

    regressor = np.load(regressor_path)
    if regressor.shape[1] != 6890:
        raise ValueError(f"Expected regressor shape (_, 6890) for SMPL vertices, got {regressor.shape}")

    map_data = load_keypoints3d_map(map_path)
    row_indices = [kp["regressor_index"] for kp in map_data["keypoints"]]
    if len(row_indices) != 21:
        raise ValueError("Map does not contain 21 keys")

    reg21 = torch.as_tensor(regressor[row_indices], dtype=torch.float32)
    return torch.matmul(reg21, output.vertices).cpu().numpy()


def build_canonical_sequence(joints_3d):
    return joints_3d.reshape(joints_3d.shape[0], -1)


def dtw_mode_offset(seq1, seq2):
    t1 = seq1.shape[0]
    t2 = seq2.shape[0]
    cost = cdist(seq1, seq2, metric="euclidean")
    dp = np.full((t1 + 1, t2 + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, t1 + 1):
        row = dp[i]
        row_prev = dp[i - 1]
        for j in range(1, t2 + 1):
            row[j] = cost[i - 1, j - 1] + min(row_prev[j - 1], row_prev[j], row[j - 1])

    i, j = t1, t2
    offsets = []
    while i > 0 and j > 0:
        offsets.append((j - 1) - (i - 1))
        a = dp[i - 1, j - 1]
        b = dp[i - 1, j]
        c = dp[i, j - 1]
        if a <= b and a <= c:
            i -= 1
            j -= 1
        elif b <= c:
            i -= 1
        else:
            j -= 1
    return Counter(offsets).most_common(1)[0][0]


def compute_offset_from_pkls(
    pkl1_path,
    pkl2_path,
    smpl_model_path,
    j_regressor_path,
    map_path,
    verbose=False,
    max_frames: Optional[int] = None,
    target_person=None,
):
    cam1_data = load_pkl_data(str(pkl1_path), target_person=target_person)
    cam2_data = load_pkl_data(str(pkl2_path), target_person=target_person)
    t = min(len(cam1_data["pose"]), len(cam2_data["pose"]))
    if max_frames is not None:
        t = min(t, int(max_frames))
    cam1_data = {
        **cam1_data,
        "pose": cam1_data["pose"][:t],
        "betas": cam1_data["betas"][:t] if np.asarray(cam1_data["betas"]).ndim > 1 else cam1_data["betas"],
    }
    cam2_data = {
        **cam2_data,
        "pose": cam2_data["pose"][:t],
        "betas": cam2_data["betas"][:t] if np.asarray(cam2_data["betas"]).ndim > 1 else cam2_data["betas"],
    }
    sink = io.StringIO()
    with redirect_stdout(sink), redirect_stderr(sink):
        model = smplx.create(
            smpl_model_path,
            model_type="smpl",
            batch_size=max(1, t),
            gender="neutral",
        ).eval()
    seq1 = build_canonical_sequence(get_canonical_joints_3d(model, cam1_data, j_regressor_path, map_path))
    seq2 = build_canonical_sequence(get_canonical_joints_3d(model, cam2_data, j_regressor_path, map_path))
    return int(dtw_mode_offset(seq1, seq2))
