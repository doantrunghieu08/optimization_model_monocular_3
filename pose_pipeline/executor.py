import copy
from pathlib import Path
import joblib
import numpy as np
from tqdm import tqdm  # Thêm thư viện tqdm tạo progress bar

from pose_pipeline.smpl_runner import create_smpl_model
from config_loader import resolve_inputs
from pose_pipeline.smpl_runner import (
    get_3d_joints_and_face_sequence,
    get_3d_joints_for_frame,
    get_face_points_for_frame,
)
from json_io import write_json
from compat import load_joblib_compat, resolve_person_payload
from preprocess_pipeline.calib import resolve_selected_offset_from_camera_profile


POSE_OUTPUT_SUBDIRS = ("keypoints3d", "metadata")


def _extract_person_payload(data):
    return resolve_person_payload(data)


def load_pkl_data(file_path, target_person=None):
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError("PKL file not found: {}".format(file_path))
    person_data = resolve_person_payload(load_joblib_compat(file_path), pkl_path=file_path, target_person=target_person)
    if person_data is None:
        raise ValueError("Cannot read person payload from {}".format(file_path))
    for key in ("pose", "trans", "betas"):
        if key not in person_data:
            raise KeyError("Missing key {!r} in {}. Available keys: {}".format(key, file_path, list(person_data.keys())))
    return person_data


_POSE_EXPORT_KEYS = ("pose", "trans", "betas", "pose_world", "trans_world")


def _select_pose_keys(person_data, selector):
    # ponytail: slice only SMPL input keys; never deepcopy/duplicate giant (T, 6890, 3) verts arrays
    total_frames = int(np.asarray(person_data["pose"]).shape[0])
    out = {}
    for key in _POSE_EXPORT_KEYS:
        value = person_data.get(key)
        if value is None:
            continue
        arr = np.asarray(value)
        out[key] = arr[selector].copy() if (arr.ndim >= 2 and arr.shape[0] == total_frames) else arr.copy()
    return out


def slice_person_frames(person_data, start, frame_count):
    total_frames = int(np.asarray(person_data["pose"]).shape[0])
    start = int(start)
    return _select_pose_keys(person_data, slice(start, min(total_frames, start + int(frame_count))))


def select_person_frames(person_data, indices):
    return _select_pose_keys(person_data, np.asarray(indices, dtype=int))


def _shared_betas(*person_data: dict) -> np.ndarray:
    betas = []
    for person in person_data:
        values = np.asarray(person["betas"], dtype=np.float32)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError(f"Expected non-empty betas with shape (frames, dims), got {values.shape}")
        betas.append(values)
    if len({values.shape[1] for values in betas}) != 1:
        raise ValueError("Camera beta dimensions do not match")
    return np.median(np.concatenate(betas, axis=0), axis=0).astype(np.float32)


def _resolve_tracking_frame_ids(person_data):
    # ponytail: direct frame_ids from WHAM pkl
    if "frame_ids" in person_data and person_data["frame_ids"] is not None:
        fids = np.asarray(person_data["frame_ids"]).astype(int).reshape(-1)
        if fids.shape[0] == int(np.asarray(person_data["pose"]).shape[0]):
            return fids.tolist()

    tracking = person_data.get("tracking_results_for_reproj")
    if not isinstance(tracking, dict) or "frame_id" not in tracking:
        return None

    frame_ids = np.asarray(tracking["frame_id"]).astype(int).reshape(-1)
    total_frames = int(np.asarray(person_data["pose"]).shape[0])
    if frame_ids.shape[0] != total_frames:
        print(
            "[Pose] Tracking frame_id length mismatch with pose frames: "
            f"{frame_ids.shape[0]} vs {total_frames}. Falling back to sequential indices."
        )
        return None
    return frame_ids.tolist()


def _clean_pose_output(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_json in output_dir.glob("pose_data_*.json"):
        try:
            old_json.unlink(missing_ok=True)
        except Exception:
            pass
    for subdir in POSE_OUTPUT_SUBDIRS:
        target_dir = output_dir / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        for old_json in target_dir.glob("pose_data_*.json"):
            try:
                old_json.unlink(missing_ok=True)
            except Exception:
                pass


def run_pose_export(config: dict) -> None:
    paths = config["paths"]
    inputs = resolve_inputs(config)
    pose_cfg = config.get("pose_export", {})

    if not pose_cfg.get("enabled", True):
        print("[Pose] Disabled by config: pose_export.enabled=false")
        return

    cam1_file = Path(inputs["cam1_pkl"])
    cam2_file = Path(inputs["cam2_pkl"])
    smpl_model_path = Path(paths["smpl_model"])
    output_dir = Path(paths["pose_output_dir"])

    if config.get("runtime", {}).get("clean_output", True):
        _clean_pose_output(output_dir)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)

    print("[Pose] Loading SMPL model...")
    model = create_smpl_model(smpl_model_path)

    target_person = inputs.get("target_person")
    print(f"[Pose] Loading camera 1: {cam1_file} (target_person={target_person})")
    cam1_data = load_pkl_data(cam1_file, target_person=target_person)
    print(f"[Pose] Loading camera 2: {cam2_file} (target_person={target_person})")
    cam2_data = load_pkl_data(cam2_file, target_person=target_person)
    cam1_tracking_frame_ids = _resolve_tracking_frame_ids(cam1_data)
    cam2_tracking_frame_ids = _resolve_tracking_frame_ids(cam2_data)

    # Report-only: which frames each camera's track covers (read by the evaluator for coverage.json).
    write_json(output_dir / "track_frames.json", {
        "camera1": None if cam1_tracking_frame_ids is None else [int(f) for f in cam1_tracking_frame_ids],
        "camera2": None if cam2_tracking_frame_ids is None else [int(f) for f in cam2_tracking_frame_ids],
    })

    offset, _ = resolve_selected_offset_from_camera_profile(config)
    if cam1_tracking_frame_ids is not None and cam2_tracking_frame_ids is not None:
        common_frame_ids = sorted(set(cam1_tracking_frame_ids) & set(cam2_tracking_frame_ids))
        if not common_frame_ids:
            raise ValueError("Camera tracks have no overlapping frame_ids")
        cam1_rows = {frame_id: row for row, frame_id in enumerate(cam1_tracking_frame_ids)}
        cam2_rows = {frame_id: row for row, frame_id in enumerate(cam2_tracking_frame_ids)}
        cam1_indices = [cam1_rows[frame_id] for frame_id in common_frame_ids]
        cam2_indices = [cam2_rows[frame_id] for frame_id in common_frame_ids]
        offset = 0
    else:
        cam1_start = max(0, -offset)
        cam2_start = max(0, offset)
        min_frames = max(0, min(len(cam1_data["pose"]) - cam1_start, len(cam2_data["pose"]) - cam2_start))
        cam1_indices = list(range(cam1_start, cam1_start + min_frames))
        cam2_indices = list(range(cam2_start, cam2_start + min_frames))
        common_frame_ids = None

    min_frames = len(cam1_indices)
    sync_result = {
        "offset": offset,
        "left_start": cam1_indices[0] if cam1_indices else 0,
        "right_start": cam2_indices[0] if cam2_indices else 0,
        "frame_count": min_frames,
        "source_pkls": {
            "camera1": str(cam1_file.resolve()),
            "camera2": str(cam2_file.resolve()),
        },
    }

    print(f"[Pose] Cam1 frames: {len(cam1_data['pose'])}")
    print(f"[Pose] Cam2 frames: {len(cam2_data['pose'])}")
    print(f"[Pose] Exporting full synced range: {min_frames} frames")
    print(f"[Pose] Using offset={offset}")
    print(f"[Pose] Exporting {min_frames} pose JSON files...")

    j_regressor_path = paths.get("j_regressor_3d", "optimization_model_monocular/models/J_regressor_body25_plus_palm27.npy")

    cam1_export_data = select_person_frames(cam1_data, cam1_indices)
    cam2_export_data = select_person_frames(cam2_data, cam2_indices)
    if min_frames:
        # Keep the master baseline identical while giving both views one body shape.
        shared_betas = _shared_betas(cam1_export_data)
        for camera_data in (cam1_export_data, cam2_export_data):
            camera_data["betas"] = np.repeat(shared_betas[None, :], min_frames, axis=0)

    use_world = bool(pose_cfg.get("use_world_coords", False))
    export_face = bool(pose_cfg.get("export_face", True))
    use_smpl_joints = bool(pose_cfg.get("use_smpl_joints", False))

    cam1_joints, cam1_faces = get_3d_joints_and_face_sequence(
        model, cam1_export_data, j_regressor_path, paths["keypoints3d_map"],
        use_world=use_world, export_face=export_face, use_smpl_joints=use_smpl_joints,
    )
    cam2_joints, cam2_faces = get_3d_joints_and_face_sequence(
        model, cam2_export_data, j_regressor_path, paths["keypoints3d_map"],
        use_world=use_world, export_face=export_face, use_smpl_joints=use_smpl_joints,
    )

    for i in tqdm(range(min_frames), desc="[Pose] Exporting JSONs", unit="frame"):
        out_frame_id = i + 1
        keypoints3d_data = {
            "camera1": cam1_joints[i],
            "camera2": cam2_joints[i],
        }
        if export_face:
            # COCO face keypoints kept outside the 21-joint skeleton (evaluation only).
            keypoints3d_data["camera1_face"] = cam1_faces[i]
            keypoints3d_data["camera2_face"] = cam2_faces[i]
        metadata_data = {
            "metadata": {
                "camera_sync": sync_result,
                "source_frame_indices": {
                    "camera1": int(common_frame_ids[i]) if common_frame_ids is not None else cam1_indices[i],
                    "camera2": int(common_frame_ids[i]) if common_frame_ids is not None else cam2_indices[i],
                },
            }
        }
        keypoints_path = output_dir / "keypoints3d" / f"pose_data_{out_frame_id}.json"
        metadata_path = output_dir / "metadata" / f"pose_data_{out_frame_id}.json"
        write_json(keypoints_path, keypoints3d_data)
        write_json(metadata_path, metadata_data)

    print(f"[Pose] Done. Output: {output_dir}")

"""## 8. Fusion phase"""
