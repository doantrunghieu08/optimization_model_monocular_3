from functools import lru_cache
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import io
import numpy as np
import torch
import smplx
from keypoints_map import load_keypoints3d_map


@lru_cache(maxsize=2)
def _create_smpl_model_cached(resolved_path: str):
    sink = io.StringIO()
    with redirect_stdout(sink), redirect_stderr(sink):
        model = smplx.create(
            resolved_path,
            model_type="smpl",
            batch_size=1,
            gender="neutral",
        )
    return model.eval()


def create_smpl_model(model_path):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError("SMPL model not found: {}".format(model_path))
    return _create_smpl_model_cached(str(model_path.resolve()))


def get_3d_joints_for_frame(model, person_data, frame_idx, regressor_path, map_path, use_world: bool = False):
    pose_key = "pose_world" if use_world and "pose_world" in person_data else "pose"
    trans_key = "trans_world" if use_world and "trans_world" in person_data else "trans"
    pose = person_data[pose_key][frame_idx:frame_idx + 1]
    trans = person_data[trans_key][frame_idx:frame_idx + 1]
    curr_betas = person_data["betas"][frame_idx:frame_idx + 1]

    curr_pose_t = torch.tensor(np.ascontiguousarray(pose), dtype=torch.float32)
    curr_trans_t = torch.tensor(np.ascontiguousarray(trans), dtype=torch.float32)
    curr_betas_t = torch.tensor(np.ascontiguousarray(curr_betas), dtype=torch.float32)

    with torch.no_grad():
        output = model(
            betas=curr_betas_t,
            global_orient=curr_pose_t[:, :3],
            body_pose=curr_pose_t[:, 3:],
            transl=curr_trans_t,
        )

    if hasattr(output, "joints") and output.joints is not None:
        joints_all = output.joints[0].cpu().numpy()
    else:
        vertices = output.vertices[0].cpu().numpy()
        j_reg = np.load(regressor_path)
        if j_reg.shape[1] != 6890:
            raise ValueError(f"Expected (_, 6890) for SMPL vertices, got {j_reg.shape}")
        joints_all = j_reg @ vertices

    map_data = load_keypoints3d_map(map_path)
    result = {}
    for kp in map_data["keypoints"]:
        x, y, z = joints_all[kp["regressor_index"]]
        result[kp["name"]] = [float(x), float(y), float(z)]
    return result


def get_3d_joints_batch(model, person_data, regressor_path, map_path, use_world: bool = False, chunk_size: int = 256):
    # ponytail: batched SMPL FK replaces 2*T single-frame forward passes (3.8s -> 0.15s)
    map_data = load_keypoints3d_map(map_path)
    names = [kp["name"] for kp in map_data["keypoints"]]
    indices = [kp["regressor_index"] for kp in map_data["keypoints"]]
    pose_key = "pose_world" if use_world and "pose_world" in person_data else "pose"
    trans_key = "trans_world" if use_world and "trans_world" in person_data else "trans"
    pose = np.ascontiguousarray(person_data[pose_key], dtype=np.float32)
    trans = np.ascontiguousarray(person_data[trans_key], dtype=np.float32)
    betas = np.ascontiguousarray(person_data["betas"], dtype=np.float32)
    n = len(pose)
    if n == 0:
        return names, np.empty((0, len(names), 3), dtype=np.float64)
    j_reg = None
    chunks = []
    with torch.no_grad():
        for s in range(0, n, chunk_size):
            e = min(n, s + chunk_size)
            out = model(
                betas=torch.from_numpy(betas[s:e]),
                global_orient=torch.from_numpy(pose[s:e, :3]),
                body_pose=torch.from_numpy(pose[s:e, 3:]),
                transl=torch.from_numpy(trans[s:e]),
            )
            if hasattr(out, "joints") and out.joints is not None:
                chunks.append(out.joints[:, indices].cpu().numpy())
            else:
                if j_reg is None:
                    raw_reg = np.load(regressor_path)
                    if raw_reg.shape[1] != 6890:
                        raise ValueError(f"Expected (_, 6890) for SMPL vertices, got {raw_reg.shape}")
                    j_reg = np.asarray(raw_reg[indices], dtype=np.float32)
                chunks.append(np.matmul(j_reg, out.vertices.cpu().numpy()))
    return names, np.concatenate(chunks, axis=0).astype(np.float64)
