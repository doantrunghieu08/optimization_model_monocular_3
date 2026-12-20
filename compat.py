import sys
import copy
import numpy as np
import joblib
import inspect

import warnings

def patch_numpy_and_inspect():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        if not hasattr(np, 'float'): np.float = float
        if not hasattr(np, 'int'): np.int = int
        if not hasattr(np, 'bool'): np.bool = bool
        if not hasattr(np, 'object'): np.object = object
        if not hasattr(np, 'typeDict'): np.typeDict = np.sctypeDict
        if not hasattr(np, 'complex'): np.complex = complex
        if not hasattr(np, 'unicode'): np.unicode = str
        if not hasattr(np, 'str'): np.str = str
    if not hasattr(inspect, 'getargspec'): inspect.getargspec = inspect.getfullargspec

def configure_stdout_encoding():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

from contextlib import contextmanager
from functools import lru_cache
import os
from pathlib import Path


def _unwrap_gvhmr_bundle(raw):
    """Unwrap GVHMR multi-person bundle {'format': ..., 'people': {...}, 'K_fullimg': ...}."""
    if not isinstance(raw, dict):
        return raw
    people = raw.get("people")
    if isinstance(people, dict) and people:
        intr = _extract_gvhmr_intrinsics(raw)
        out = {}
        for tid, entry in people.items():
            if isinstance(entry, dict):
                item = dict(entry)
                item.setdefault("person_id", str(tid))
                if intr is not None and not any(k in item for k in ("K_fullimg", "K", "intrinsics")):
                    item["K_fullimg"] = intr
                out[tid] = item
        return out
    if isinstance(people, list) and people:
        intr = _extract_gvhmr_intrinsics(raw)
        out = {}
        for i, entry in enumerate(people):
            if isinstance(entry, dict):
                tid = str(entry.get("person_id", entry.get("track_id", entry.get("id", f"p{i}"))))
                item = dict(entry)
                item.setdefault("person_id", tid)
                if intr is not None and not any(k in item for k in ("K_fullimg", "K", "intrinsics")):
                    item["K_fullimg"] = intr
                out[tid] = item
        return out
    return raw


@lru_cache(maxsize=max(4, int(os.environ.get("PKL_CACHE_SIZE", "4"))))
def _load_joblib_cached(abs_path, mtime_ns, size):
    # ponytail: cache hot pkl/pt/pth per worker (raise via PKL_CACHE_SIZE on High-RAM)
    if Path(abs_path).suffix.lower() in ('.pt', '.pth'):
        try:
            import torch
            return _unwrap_gvhmr_bundle(torch.load(abs_path, map_location='cpu', weights_only=False))
        except Exception:
            pass
    with open(abs_path, 'rb') as f:
        return _unwrap_gvhmr_bundle(joblib.load(f))


def load_joblib_compat(filepath):
    abs_path = os.path.abspath(str(filepath))
    st = os.stat(abs_path)
    return _load_joblib_cached(abs_path, st.st_mtime_ns, st.st_size)


def normalize_person_name(target_person):
    if target_person is None:
        return None
    s = str(target_person).strip().lower()
    if s in ("aria1", "aria_1", "aria-1"):
        return "aria01"
    if s in ("aria2", "aria_2", "aria-2"):
        return "aria02"
    return s


# association.method=track_assoc (track_association.py): realpath of a Slave pkl -> the mapping
# {matched Slave track: person} that replaces its *_person_mapping.txt inside person_mapping_override().
_MAPPING_OVERRIDES = {}


def _mapping_key(pkl_path):
    return os.path.realpath(str(pkl_path))


@contextmanager
def person_mapping_override(overrides):
    """Inside the block, parse_person_mapping(pkl) returns overrides[pkl] (track -> person) instead of
    reading the pkl's *_person_mapping.txt; every reader (pose export, fusion, mask, 2D, MUC) then
    resolves the person's tracks from it. Used per unit for the Slave under association.method =
    track_assoc. Empty overrides = no change."""
    saved = dict(_MAPPING_OVERRIDES)
    _MAPPING_OVERRIDES.update({_mapping_key(p): {str(k): str(v).lower() for k, v in m.items()}
                               for p, m in (overrides or {}).items()})
    try:
        yield
    finally:
        _MAPPING_OVERRIDES.clear()
        _MAPPING_OVERRIDES.update(saved)


def person_mapping_signature(pkl_path):
    """'' when the pkl's mapping file is used; otherwise a stable text of its override, for caches
    that are keyed by (pkl, person) and live across units."""
    if pkl_path is None or not _MAPPING_OVERRIDES:
        return ""
    m = _MAPPING_OVERRIDES.get(_mapping_key(pkl_path))
    return "" if m is None else "|override:" + ",".join(f"{k}={v}" for k, v in sorted(m.items()))


def parse_person_mapping(pkl_path):
    if pkl_path is None:
        return {}
    #track id -> person for one WHAM pkl, from its own folder only.

    """`<pkl stem>_person_mapping.txt` wins; otherwise the folder's single *person_mapping.txt.
    Several mappings and none named after this pkl -> error. Parent folders are never searched:
    that used to hand one camera's labels to every pkl of a shared folder (wrong identity).
    Inside person_mapping_override() the override of this pkl is returned and no file is read."""
    if _MAPPING_OVERRIDES:
        override = _MAPPING_OVERRIDES.get(_mapping_key(pkl_path))
        if override is not None:
            return dict(override)
    pkl_path = Path(pkl_path)
    own = pkl_path.parent / f"{pkl_path.stem}_person_mapping.txt"
    if own.is_file():
        candidates = [own]
    else:
        candidates = sorted(pkl_path.parent.glob("*person_mapping.txt"))
        if len(candidates) > 1:
            raise ValueError(
                f"{len(candidates)} person mappings next to {pkl_path.name} and none is "
                f"{own.name}: {[c.name for c in candidates]}. Keep one WHAM pkl per folder "
                "(exo/<cam>/<seq>_<cam>_wham/) or name the mapping after the pkl.")
    mapping = {}
    if candidates:
        for line in candidates[0].read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                mapping[k.strip()] = v.strip().lower()
    return mapping


def resolve_target_track_ids(wham_data, pkl_path=None, target_person=None):
    """Return the set of track keys in wham_data that belong to target_person."""
    if not isinstance(wham_data, dict) and "defaultdict" not in str(type(wham_data)):
        return set()
    if target_person is not None:
        target_str = normalize_person_name(target_person)
        if pkl_path is not None:
            mapping = parse_person_mapping(pkl_path)
            found = set()
            for track_str, person_name in mapping.items():
                if person_name == target_str:
                    track_id = int(track_str) if track_str.isdigit() else track_str
                    if track_id in wham_data:
                        found.add(track_id)
                    elif str(track_id) in wham_data:
                        found.add(str(track_id))
            if found or mapping:
                return found
        for cand in (target_person, target_str, int(target_str) if target_str.isdigit() else None):
            if cand is not None and cand in wham_data:
                return {cand}
        if target_str.startswith("s") and target_str[1:].isdigit() and 0 in wham_data:
            return {0}
        return set()
    if 0 in wham_data:
        return {0}
    if "0" in wham_data:
        return {"0"}
    best_key, max_frames = None, -1
    for k, v in wham_data.items():
        if isinstance(v, dict) and "pose" in v and len(v["pose"]) > max_frames:
            best_key, max_frames = k, len(v["pose"])
    return {best_key} if best_key is not None else set()


def _payload_frame_ids(payload):
    frame_ids = payload.get("frame_ids")
    per_frame = payload.get("pose", [])
    if frame_ids is None and isinstance(payload.get("tracking_results_for_reproj"), dict):
        frame_ids = payload["tracking_results_for_reproj"].get("frame_id")
    if frame_ids is None and payload.get("frame_id") is not None:
        # A track of WHAM's tracking_results.pth: frame_id + keypoints (2D with confidence).
        frame_ids, per_frame = payload["frame_id"], payload.get("keypoints", [])
    if frame_ids is None:
        return None
    if hasattr(frame_ids, "detach"):  # torch tensor
        frame_ids = frame_ids.detach().cpu().numpy()
    frame_ids = np.asarray(frame_ids).astype(int).reshape(-1)
    return frame_ids if per_frame is not None and len(frame_ids) == len(per_frame) else None


def _frame_count(payload):
    ids = _payload_frame_ids(payload)
    return len(ids) if ids is not None else len(payload.get("pose", []))


def _merge_frame_value(values, lengths, rows):
    if any(value is None for value in values):
        return None
    if all(isinstance(value, dict) for value in values):
        merged = {}
        for key in values[0]:
            if all(key in value for value in values):
                item = _merge_frame_value([value[key] for value in values], lengths, rows)
                if item is not None:
                    merged[key] = item
        return merged or None
    if not all(hasattr(value, "__len__") and len(value) == length for value, length in zip(values, lengths)):
        return None
    selected = [values[candidate][row] for candidate, row in rows]
    if all(isinstance(value, np.ndarray) for value in values):
        return np.asarray(selected)
    if all(isinstance(value, list) for value in values):
        return selected
    try:
        import torch
        if all(torch.is_tensor(value) for value in values):
            return torch.stack(selected)
    except ImportError:
        pass
    return None


def _merge_person_tracks(candidates):
    """Join re-ID fragments by absolute frame id; the longest track wins overlaps.
    Works for WHAM pkl tracks (frame_ids / pose) and tracking_results.pth tracks
    (frame_id / keypoints), so every fragment of a person keeps its 2D keypoints."""
    candidates = sorted(candidates, key=_frame_count, reverse=True)
    frame_ids = [_payload_frame_ids(value) for value in candidates]
    if len(candidates) == 1 or any(ids is None for ids in frame_ids):
        return candidates[0]

    chosen = {}
    for candidate, ids in enumerate(frame_ids):
        for row, frame_id in enumerate(ids):
            chosen.setdefault(int(frame_id), (candidate, row))
    ordered_ids = sorted(chosen)
    rows = [chosen[frame_id] for frame_id in ordered_ids]
    lengths = [len(ids) for ids in frame_ids]
    # ponytail: shallow copy (frame arrays overwritten below); avoid splitting aliased verts/verts_cam
    merged = dict(candidates[0])
    shared_keys = set.intersection(*(set(value) for value in candidates))
    aliased_verts = (
        "verts" in shared_keys and "verts_cam" in shared_keys
        and all(c.get("verts") is c.get("verts_cam") for c in candidates)
    )
    for key in shared_keys:
        if aliased_verts and key == "verts_cam":
            continue
        value = _merge_frame_value([candidate[key] for candidate in candidates], lengths, rows)
        if value is not None:
            merged[key] = value
    if aliased_verts and "verts" in merged:
        merged["verts_cam"] = merged["verts"]
    merged["frame_ids"] = np.asarray(ordered_ids)
    return merged


_smpl_model_cache = None


def _to_np(x):
    if x is None:
        return None
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def is_gvhmr_payload(data):
    if not isinstance(data, dict):
        return False
    if "smpl_params_incam" in data:
        return True
    for nested in ("gvhmr", "pred", "result"):
        sub = data.get(nested)
        if isinstance(sub, dict) and "smpl_params_incam" in sub:
            return True
    return False


def smpl_verts_from_params(pose, trans, betas, chunk_size=256):
    """Compute (T, 6890, 3) SMPL vertices in camera coordinates from pose/trans/betas."""
    pose_arr = _to_np(pose)
    trans_arr = _to_np(trans)
    betas_arr = _to_np(betas)
    if pose_arr is None or trans_arr is None or betas_arr is None:
        return None
    pose_arr = np.asarray(pose_arr, dtype=np.float32)
    trans_arr = np.asarray(trans_arr, dtype=np.float32)
    betas_arr = np.asarray(betas_arr, dtype=np.float32)
    n_frames = len(pose_arr)
    if n_frames == 0:
        return None
    if pose_arr.ndim == 2 and pose_arr.shape[1] == 66:
        pose_arr = np.pad(pose_arr, ((0, 0), (0, 6)))
    if betas_arr.ndim == 1:
        betas_arr = np.tile(betas_arr.reshape(1, -1), (n_frames, 1))
    elif betas_arr.shape[0] == 1 and n_frames > 1:
        betas_arr = np.tile(betas_arr, (n_frames, 1))
    global _smpl_model_cache
    if _smpl_model_cache is None:
        patch_numpy_and_inspect()
        from pose_pipeline.smpl_runner import create_smpl_model
        model_path = Path(__file__).resolve().parent / "models" / "SMPL_NEUTRAL.pkl"
        _smpl_model_cache = create_smpl_model(str(model_path))
    import torch
    chunks = []
    with torch.no_grad():
        for s0 in range(0, n_frames, chunk_size):
            s1 = min(n_frames, s0 + chunk_size)
            out = _smpl_model_cache(
                body_pose=torch.as_tensor(pose_arr[s0:s1, 3:], dtype=torch.float32),
                global_orient=torch.as_tensor(pose_arr[s0:s1, :3], dtype=torch.float32),
                transl=torch.as_tensor(trans_arr[s0:s1], dtype=torch.float32),
                betas=torch.as_tensor(betas_arr[s0:s1], dtype=torch.float32),
            )
            chunks.append(out.vertices.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _extract_gvhmr_intrinsics(data):
    for key in ("K_fullimg", "K", "intrinsics"):
        raw = _to_np(data.get(key))
        if raw is None:
            continue
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 3 and arr.shape[1:] == (3, 3):
            arr = arr[0]
        if arr.shape == (3, 3) and np.isfinite(arr).all() and arr[0, 0] > 0 and arr[1, 1] > 0:
            return arr.tolist()
    return None


def _find_gvhmr_2d_tracking(data, pkl_path=None, target_str=None):
    """Resolve 2D keypoints dict {'keypoints': (T,J,3+), 'frame_id': (T,)} for GVHMR output."""
    if isinstance(data.get("tracking_results_for_reproj"), dict) and "keypoints" in data["tracking_results_for_reproj"]:
        return data["tracking_results_for_reproj"]
    for key in ("keypoints_2d", "vitpose", "kp2d"):
        raw = _to_np(data.get(key))
        if raw is not None and raw.ndim == 3 and raw.shape[2] >= 3:
            fids = _to_np(data.get("frame_ids"))
            if fids is None or len(fids) != len(raw):
                fids = np.arange(len(raw), dtype=int)
            return {"keypoints": raw, "frame_id": np.asarray(fids, dtype=int).reshape(-1)}
    if pkl_path is None:
        return None
    p = Path(pkl_path)
    pid = str(data["person_id"]).strip() if data.get("person_id") is not None else None
    tokens = []
    for tok in (pid, target_str, p.stem.split("_")[-1] if "_" in p.stem else None):
        if tok and tok not in tokens:
            tokens.append(tok)
    patterns = []
    for tok in tokens:
        patterns.extend([
            f"keypoints_2d_{tok}.npz", f"preprocess/keypoints_2d_{tok}.npz",
            f"keypoints_2d*{tok}*.npz", f"preprocess/keypoints_2d*{tok}*.npz",
            f"preprocess/vitpose*{tok}*.pt", f"vitpose*{tok}*.pt",
            f"keypoints_2d*{tok}*.pt", f"preprocess/keypoints_2d*{tok}*.pt",
        ])
    if not pid:
        patterns.extend([
            "keypoints_2d*.npz", "preprocess/keypoints_2d*.npz",
            "preprocess/vitpose*.pt", "vitpose*.pt", "keypoints_2d*.pt", "preprocess/keypoints_2d*.pt",
        ])
    for pat in patterns:
        matches = sorted(p.parent.glob(pat))
        if matches:
            try:
                match = matches[0]
                obs = None
                if match.suffix.lower() == ".npz":
                    with np.load(match, allow_pickle=False) as z:
                        kpts_np = np.asarray(z["keypoints"]) if "keypoints" in z else None
                        fids = np.asarray(z["frame_ids"]) if "frame_ids" in z else (np.asarray(z["frame_id"]) if "frame_id" in z else None)
                        obs = np.asarray(z["observed_mask"]) if "observed_mask" in z else None
                else:
                    raw = load_joblib_compat(match)
                    if isinstance(raw, dict) and "keypoints" in raw:
                        kpts_np = _to_np(raw["keypoints"])
                        fids = _to_np(raw.get("frame_id", raw.get("frame_ids")))
                        obs = _to_np(raw.get("observed_mask"))
                    else:
                        kpts_np = _to_np(raw)
                        fids = None
                if kpts_np is not None and kpts_np.ndim == 3 and kpts_np.shape[2] >= 3:
                    if obs is not None and len(obs) == len(kpts_np):
                        kpts_np = np.array(kpts_np, copy=True)
                        kpts_np[~np.asarray(obs, dtype=bool), :, 2] = 0.0
                    if fids is None or len(fids) != len(kpts_np):
                        fids = np.arange(len(kpts_np), dtype=int)
                    return {"keypoints": kpts_np, "frame_id": np.asarray(fids, dtype=int).reshape(-1)}
            except Exception:
                pass
    return None


def _gvhmr_to_payload(data, pkl_path=None, target_str=None):
    # ponytail: translate GVHMR HMR4D prediction into canonical SMPL payload shared by all stages
    src = data
    if "smpl_params_incam" not in src:
        for nested in ("gvhmr", "pred", "result"):
            if isinstance(src.get(nested), dict) and "smpl_params_incam" in src[nested]:
                src = src[nested]
                break
    incam = src.get("smpl_params_incam", {})
    glob = src.get("smpl_params_global", {}) or {}

    bp = _to_np(incam.get("body_pose"))
    if bp is not None and bp.ndim == 2 and bp.shape[1] == 63:
        bp = np.pad(bp, ((0, 0), (0, 6)))
    go = _to_np(incam.get("global_orient"))
    pose = np.concatenate([go, bp], axis=-1) if (go is not None and bp is not None) else None
    trans = _to_np(incam.get("transl"))
    betas = _to_np(incam.get("betas"))

    bp_g = _to_np(glob.get("body_pose", bp))
    if bp_g is not None and bp_g.ndim == 2 and bp_g.shape[1] == 63:
        bp_g = np.pad(bp_g, ((0, 0), (0, 6)))
    go_g = _to_np(glob.get("global_orient"))
    pose_world = np.concatenate([go_g, bp_g], axis=-1) if (go_g is not None and bp_g is not None) else None
    trans_world = _to_np(glob.get("transl"))

    n_frames = len(pose) if pose is not None else 0
    fids = _to_np(data.get("frame_ids", src.get("frame_ids")))
    frame_ids = np.asarray(fids, dtype=int).reshape(-1) if (fids is not None and len(fids) == n_frames) else np.arange(n_frames, dtype=int)

    # ponytail: never synthesize/pin (T, 6890, 3) SMPL verts here; only fusion/mask/label build them on demand
    verts = _to_np(data.get("verts_cam", data.get("verts", src.get("verts_cam", src.get("verts")))))

    payload = {
        "pose": pose,
        "trans": trans,
        "betas": betas,
        "pose_world": pose_world,
        "trans_world": trans_world,
        "frame_ids": frame_ids,
        "verts": verts,
        "verts_cam": verts,
        "tracking_results_for_reproj": _find_gvhmr_2d_tracking(data, pkl_path=pkl_path, target_str=target_str),
        "source_model": "gvhmr",
    }
    intr = _extract_gvhmr_intrinsics(data) or _extract_gvhmr_intrinsics(src)
    if intr is not None:
        payload["intrinsics"] = intr
    for extra_key in ("observed", "observed_mask", "valid_mask"):
        if extra_key in data:
            payload[extra_key] = _to_np(data[extra_key])
        elif extra_key in src:
            payload[extra_key] = _to_np(src[extra_key])
    return payload


def resolve_person_payload(wham_data, pkl_path=None, target_person=None):
    target_str = normalize_person_name(target_person) if target_person is not None else None

    # ponytail: sibling GVHMR .pt lookup when pkl_path points to another person's .pt file
    if target_str is not None and pkl_path is not None:
        p = Path(pkl_path)
        if p.suffix.lower() in (".pt", ".pth") and is_gvhmr_payload(wham_data) and target_str not in p.stem.lower():
            candidates = [
                c for c in sorted(p.parent.glob(f"*{target_str}*.pt"))
                if not c.name.lower().startswith(("vitpose", "keypoints_2d", "tracking_results"))
            ]
            if candidates:
                pkl_path = candidates[0]
                wham_data = load_joblib_compat(pkl_path)

    if is_gvhmr_payload(wham_data):
        subj = normalize_person_name(wham_data.get("subject")) if wham_data.get("subject") else None
        if target_str and subj and target_str != subj:
            return None
        return _gvhmr_to_payload(wham_data, pkl_path=pkl_path, target_str=target_str)

    if not isinstance(wham_data, dict) and "defaultdict" not in str(type(wham_data)):
        if isinstance(wham_data, list):
            for v in wham_data:
                if isinstance(v, dict):
                    return _gvhmr_to_payload(v, pkl_path=pkl_path, target_str=target_str) if is_gvhmr_payload(v) else v
        return None

    def _finalize(entry):
        if isinstance(entry, dict) and is_gvhmr_payload(entry):
            return _gvhmr_to_payload(entry, pkl_path=pkl_path, target_str=target_str)
        return entry

    if target_person is not None:
        if pkl_path is not None:
            mapping = parse_person_mapping(pkl_path)
            candidate_tracks = []
            for track_str, person_name in mapping.items():
                if person_name == target_str:
                    track_id = int(track_str) if track_str.isdigit() else track_str
                    if track_id in wham_data:
                        candidate_tracks.append(_finalize(wham_data[track_id]))
                    elif str(track_id) in wham_data:
                        candidate_tracks.append(_finalize(wham_data[str(track_id)]))
            if candidate_tracks:
                return _merge_person_tracks(candidate_tracks)
            if mapping:
                # ponytail: strict identity - mapping exists but target is missing, never substitute another person
                return None

        if target_person in wham_data:
            return _finalize(wham_data[target_person])
        if target_str in wham_data:
            return _finalize(wham_data[target_str])
        if target_str.isdigit() and int(target_str) in wham_data:
            return _finalize(wham_data[int(target_str)])
        if target_str.startswith("s") and target_str[1:].isdigit() and 0 in wham_data:
            return _finalize(wham_data[0])

        # ponytail: strict identity - do NOT guess or substitute another person when target_person is specified
        return None

    if 0 in wham_data:
        return _finalize(wham_data[0])
    if "0" in wham_data:
        return _finalize(wham_data["0"])
    best_person = None
    max_frames = -1
    for k, v in wham_data.items():
        if isinstance(v, dict) and ("pose" in v or is_gvhmr_payload(v)):
            cand = _finalize(v)
            flen = len(cand["pose"]) if cand and cand.get("pose") is not None else 0
            if flen > max_frames:
                max_frames = flen
                best_person = cand
    if best_person is not None:
        return best_person
    for v in wham_data.values():
        if isinstance(v, dict):
            return _finalize(v)
    return None

