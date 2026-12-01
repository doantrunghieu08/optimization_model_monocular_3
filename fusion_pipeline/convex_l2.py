"""Convex-L2 banded two-view fusion (fusion.method=convex_l2, calibration-free, GT-free).

Jointly aligns Slave to Master with weighted whole-body Kabsch rotations and solves
the exact O(T) convex trajectory objective with second-order acceleration smoothing
(scipy.linalg.solveh_banded), then rebuilds via forward kinematics with Master bone
lengths so MBLE matches the Master baseline.

Objective per contiguous segment (pelvis-centered coordinates):
    min_{R_t in SO(3), X}
        sum_{t,j} [ aM_{t,j} ||X_{t,j} - M_{t,j}||^2
                  + aS_{t,j} ||X_{t,j} - R_t S_{t,j}||^2 ]
        + lambda_accel * ||D_2 X||_F^2
        + lambda_rot * sum_t ||R_t - R_{t-1}||_F^2

Reliability priors aM, aS require no training and no GT: only depth-explosion frames
(bbox collapse z >= 10m) and mesh-occluded joints are down-weighted.
"""
import numpy as np
from scipy.linalg import solveh_banded

from fusion_pipeline.aotr import _ordered_bones
from fusion_pipeline.naive import kabsch_rotation
from fusion_pipeline.partwise import _depth_outlier_flags, _orthonormalize

REQUIRED = ("pelvis", "left_hip", "right_hip")


def _d2t_d2_banded(n_frames):
    """Upper-banded (3, T) storage of D2^T @ D2 for solveh_banded(lower=False)."""
    ab = np.zeros((3, n_frames), dtype=float)
    for t in range(max(0, n_frames - 2)):
        ab[2, t] += 1.0
        ab[2, t + 1] += 4.0
        ab[2, t + 2] += 1.0
        ab[1, t + 1] -= 2.0
        ab[1, t + 2] -= 2.0
        ab[0, t + 2] += 1.0
    return ab


def _project_fk(X, M, names, bones_idx):
    """Rebuild skeleton along X's bone unit directions with Master's exact bone lengths."""
    out = X.copy()
    pel_i = names.index("pelvis")
    out[:, pel_i] = M[:, pel_i]
    for ci, pi in bones_idx:
        mv = M[:, ci] - M[:, pi]
        ml = np.linalg.norm(mv, axis=-1, keepdims=True)
        xv = X[:, ci] - X[:, pi]
        xl = np.linalg.norm(xv, axis=-1, keepdims=True)
        u = np.where(xl > 1e-9, xv / np.maximum(xl, 1e-9), mv / np.maximum(ml, 1e-9))
        out[:, ci] = out[:, pi] + np.where(ml > 1e-9, u * ml, mv)
    return out


def _estimate_static_rotation(Mc, Sc, w_pair, inlier_deg=20.0):
    """Zero-GT robust static camera rotation R_cam (Slave -> Master) via weighted medoid + IRLS."""
    T = len(Mc)
    fw = np.mean(w_pair, axis=1)
    R_per = np.empty((T, 3, 3), dtype=float)
    for t in range(T):
        H = (w_pair[t, :, None] * Mc[t]).T @ Sc[t]
        R_per[t] = _orthonormalize(H) if np.linalg.norm(H) > 1e-9 else kabsch_rotation(Sc[t], Mc[t])
    good = np.where(fw >= max(1e-6, 0.25 * float(np.max(fw))))[0]
    if len(good) < 3:
        good = np.arange(T)
    cands = good[::max(1, len(good) // 50)]
    best_R, best_score = R_per[cands[0]], float("inf")
    for idx in cands:
        R0 = R_per[idx]
        ang = np.degrees(np.arccos(np.clip((np.einsum("tij,ij->t", R_per[good], R0) - 1.0) / 2.0, -1.0, 1.0)))
        score = float(np.sum(fw[good] * np.minimum(ang, 45.0)))
        if score < best_score:
            best_score, best_R = score, R0
    R_cam = best_R
    for _ in range(3):
        ang = np.degrees(np.arccos(np.clip((np.einsum("tij,ij->t", R_per, R_cam) - 1.0) / 2.0, -1.0, 1.0)))
        inl = fw * (ang <= inlier_deg)
        if np.sum(inl) <= 1e-9:
            inl = fw * np.exp(-(ang / max(inlier_deg, 1.0)) ** 2)
        H = np.einsum("tj,tji,tjk->ik", w_pair * (inl[:, None] / max(float(np.max(inl)), 1e-9)), Mc, Sc)
        if np.linalg.norm(H) > 1e-9:
            R_cam = _orthonormalize(H)
    return R_cam


def _validate_config(config):
    cfg = dict(config or {})
    lambda_accel = float(cfg.get("lambda_accel", 1.0))
    lambda_rot = float(cfg.get("lambda_rot", 0.0))
    lambda_ori_accel = float(cfg.get("lambda_ori_accel", 4.0))
    depth_w = float(cfg.get("depth_outlier_weight", 0.05))
    occ_w = float(cfg.get("occluded_joint_weight", 0.15))
    depth_ratio = float(cfg.get("depth_outlier_ratio", 1.5))
    depth_min_m = float(cfg.get("depth_outlier_min_m", 10.0))
    conf_power = float(cfg.get("conf_2d_power", 1.0))
    min_conf_w = float(cfg.get("min_conf_2d_weight", 0.15))
    iters = cfg.get("iterations", 4)
    if not np.isfinite(lambda_accel) or lambda_accel < 0.0:
        raise ValueError(f"convex_l2.lambda_accel must be finite and >= 0, got {lambda_accel}")
    if not np.isfinite(lambda_rot) or lambda_rot < 0.0:
        raise ValueError(f"convex_l2.lambda_rot must be finite and >= 0, got {lambda_rot}")
    if not np.isfinite(lambda_ori_accel) or lambda_ori_accel < 0.0:
        raise ValueError(f"convex_l2.lambda_ori_accel must be finite and >= 0, got {lambda_ori_accel}")
    if not (np.isfinite(depth_w) and 0.0 < depth_w <= 1.0):
        raise ValueError(f"convex_l2.depth_outlier_weight must be in (0, 1], got {depth_w}")
    if not (np.isfinite(occ_w) and 0.0 < occ_w <= 1.0):
        raise ValueError(f"convex_l2.occluded_joint_weight must be in (0, 1], got {occ_w}")
    if not np.isfinite(conf_power) or conf_power < 0.0:
        raise ValueError(f"convex_l2.conf_2d_power must be finite and >= 0, got {conf_power}")
    if not (np.isfinite(min_conf_w) and 0.0 < min_conf_w <= 1.0):
        raise ValueError(f"convex_l2.min_conf_2d_weight must be in (0, 1], got {min_conf_w}")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError(f"convex_l2.iterations must be a positive integer, got {iters}")
    return dict(
        lambda_accel=lambda_accel,
        lambda_rot=lambda_rot,
        static_orientation=bool(cfg.get("static_orientation", True)),
        lambda_ori_accel=lambda_ori_accel,
        smooth_root=bool(cfg.get("smooth_root", True)),
        use_prior=bool(cfg.get("use_prior", True)),
        depth_outlier_weight=depth_w,
        occluded_joint_weight=occ_w,
        depth_outlier_ratio=depth_ratio,
        depth_outlier_min_m=depth_min_m,
        conf_2d_power=conf_power,
        min_conf_2d_weight=min_conf_w,
        fk_project=bool(cfg.get("fk_project", True)),
        iterations=iters,
    )


def _joint_conf_2d(conf_frame, joint_name):
    if not isinstance(conf_frame, dict):
        return None
    val = conf_frame.get(joint_name)
    if val is None:
        return None
    if isinstance(val, (int, float)):
        c = float(val)
    else:
        arr = np.asarray(val, dtype=float).reshape(-1)
        if arr.size < 3:
            return None
        c = float(arr[2])
    return float(np.clip(c, 0.0, 1.0)) if np.isfinite(c) else None


def _fuse_segment(master_frames, slave_frames, opts, vis_master=None, vis_slave=None,
                  conf_master=None, conf_slave=None):
    all_names = list(master_frames[0])
    shared = [k for k in all_names if k in slave_frames[0]]
    missing = [j for j in REQUIRED if j not in shared]
    if missing:
        raise ValueError(f"convex_l2 fusion requires shared joints {missing}")

    T, J = len(master_frames), len(shared)
    M = np.array([[np.asarray(f[n], dtype=float) for n in shared] for f in master_frames], dtype=float)
    S = np.array([[np.asarray(f[n], dtype=float) for n in shared] for f in slave_frames], dtype=float)
    pel_i, lh_i, rh_i = shared.index("pelvis"), shared.index("left_hip"), shared.index("right_hip")
    cm = M[:, pel_i : pel_i + 1, :]
    cs = S[:, pel_i : pel_i + 1, :]
    Mc, Sc = M - cm, S - cs

    aM = np.ones((T, J), dtype=float)
    aS = np.ones((T, J), dtype=float)
    depth_outliers = 0
    occ_m_count = 0
    occ_s_count = 0

    if opts["use_prior"]:
        zm = 0.5 * (M[:, lh_i, 2] + M[:, rh_i, 2])
        zs = 0.5 * (S[:, lh_i, 2] + S[:, rh_i, 2])
        m_exp, s_exp = _depth_outlier_flags(zm, zs, opts["depth_outlier_ratio"], opts["depth_outlier_min_m"])
        aM[m_exp] *= opts["depth_outlier_weight"]
        aS[s_exp] *= opts["depth_outlier_weight"]
        depth_outliers = int(np.sum(m_exp | s_exp))
        if vis_master is not None:
            for t, vm in enumerate(vis_master):
                if vm:
                    for j, n in enumerate(shared):
                        if not vm.get(n, True):
                            aM[t, j] *= opts["occluded_joint_weight"]
                            occ_m_count += 1
        if vis_slave is not None:
            for t, vs in enumerate(vis_slave):
                if vs:
                    for j, n in enumerate(shared):
                        if not vs.get(n, True):
                            aS[t, j] *= opts["occluded_joint_weight"]
                            occ_s_count += 1
        conf_2d_used = 0
        if opts["conf_2d_power"] > 0.0:
            p2d, w_min = opts["conf_2d_power"], opts["min_conf_2d_weight"]
            for weights_arr, conf_seq in ((aM, conf_master), (aS, conf_slave)):
                if conf_seq is None:
                    continue
                for t, cf in enumerate(conf_seq):
                    if not cf:
                        continue
                    for j, n in enumerate(shared):
                        c = _joint_conf_2d(cf, n)
                        if c is not None:
                            weights_arr[t, j] *= max(w_min, c ** p2d)
                            conf_2d_used += 1
    else:
        conf_2d_used = 0

    R = np.array([kabsch_rotation(Sc[t], Mc[t]) for t in range(T)], dtype=float)
    Srot = np.einsum("tij,tkj->tki", R, Sc)
    X = (aM[..., None] * Mc + aS[..., None] * Srot) / np.maximum(aM + aS, 1e-9)[..., None]

    la, lr = opts["lambda_accel"], opts["lambda_rot"]
    ab_base = _d2t_d2_banded(T) * la

    for _ in range(opts["iterations"]):
        for t in range(T):
            H = (aS[t, :, None] * X[t]).T @ Sc[t]
            if lr > 0.0 and T > 1:
                if t > 0:
                    H = H + lr * R[t - 1]
                if t < T - 1:
                    H = H + lr * R[t + 1]
            R[t] = _orthonormalize(H)
        Srot = np.einsum("tij,tkj->tki", R, Sc)
        rhs = aM[..., None] * Mc + aS[..., None] * Srot
        diag_w = np.maximum(aM + aS, 1e-6)
        if la > 0.0 and T >= 3:
            for j in range(J):
                ab = ab_base.copy()
                ab[2, :] += diag_w[:, j]
                X[:, j, :] = solveh_banded(ab, rhs[:, j, :], lower=False, overwrite_ab=True, overwrite_b=True)
        else:
            X = rhs / diag_w[..., None]

    X_world = X + cm
    if opts["fk_project"]:
        shared_set = set(shared)
        bones_idx = [(shared.index(c), shared.index(p))
                     for c, p in _ordered_bones(master_frames[0])
                     if c in shared_set and p in shared_set]
        X_world = _project_fk(X_world, M, shared, bones_idx)

    if opts["static_orientation"] and T >= 2:
        # ponytail: decoupled static-camera SO(3) orientation fusion — PA-MPJPE & MBLE strictly invariant,
        # recovers global orientation from Slave on occluded/unobserved Master frames via banded D2 smoothing.
        R_cam = _estimate_static_rotation(Mc, Sc, np.sqrt(aM * aS))
        wm, ws = np.mean(aM, axis=1), np.mean(aS, axis=1)
        DeltaR = np.einsum("ij,tkj->tik", R_cam, R)  # R_cam @ R[t]^T
        rhs_R = wm[:, None, None] * np.eye(3)[None] + ws[:, None, None] * DeltaR
        diag_r = np.maximum(wm + ws, 1e-6)
        lo = opts["lambda_ori_accel"]
        if lo > 0.0 and T >= 3:
            ab_o = _d2t_d2_banded(T) * lo
            ab_o[2, :] += diag_r
            M_rot = solveh_banded(ab_o, rhs_R.reshape(T, 9), lower=False, overwrite_ab=True, overwrite_b=True).reshape(T, 3, 3)
        else:
            M_rot = rhs_R / diag_r[:, None, None]
        Q = np.array([_orthonormalize(M_rot[t]) for t in range(T)], dtype=float)
        X_world = np.einsum("tij,tkj->tki", Q, X_world - cm) + cm

    if opts["smooth_root"] and la > 0.0 and T >= 3:
        # ponytail: smooth raw pelvis translation with the same banded D2 penalty (PA/MPJPE/MBLE invariant, cuts camera-frame Accel jitter)
        ab_r = ab_base.copy()
        ab_r[2, :] += 1.0
        cm_smooth = solveh_banded(ab_r, cm[:, 0, :], lower=False, overwrite_ab=True, overwrite_b=False)[:, None, :]
        X_world = X_world + (cm_smooth - cm)

    out = []
    for t, m_frame in enumerate(master_frames):
        pose = {k: np.asarray(m_frame[k], dtype=float).tolist() for k in all_names}
        for j, n in enumerate(shared):
            pose[n] = X_world[t, j].tolist()
        out.append(pose)

    diag = {
        "mode": "convex_l2",
        "frames": T,
        "segments": 1,
        "lambda_accel": la,
        "lambda_rot": lr,
        "static_orientation": opts["static_orientation"],
        "lambda_ori_accel": opts["lambda_ori_accel"],
        "smooth_root": opts["smooth_root"],
        "use_prior": opts["use_prior"],
        "fk_project": opts["fk_project"],
        "iterations": opts["iterations"],
        "depth_outlier_frames": depth_outliers,
        "occluded_master_joints": occ_m_count,
        "occluded_slave_joints": occ_s_count,
        "conf_2d_weighted_joints": conf_2d_used,
        "sequence_stability": {"status": "disabled"},
    }
    return out, diag


def fuse_convex_l2(master_frames, slave_frames, config=None, vis_master=None, vis_slave=None,
                   conf_master=None, conf_slave=None, frame_ids=None):
    """Return (camera1 frames as lists, diagnostics). Inputs: per-frame {joint: xyz}."""
    if len(master_frames) != len(slave_frames) or not master_frames:
        raise ValueError("convex_l2 fusion needs equally long, non-empty Master/Slave sequences")
    opts = _validate_config(config)
    if frame_ids is not None:
        ids = np.asarray(frame_ids, dtype=float)
        if (ids.shape != (len(master_frames),) or not np.isfinite(ids).all()
                or np.any(ids != np.floor(ids)) or np.any(np.diff(ids) <= 0)):
            raise ValueError("frame_ids must be increasing integer video frames, one per pose")
        runs = np.split(np.arange(len(ids)), np.flatnonzero(np.diff(ids) != 1) + 1)
        if len(runs) > 1:
            frames, diagnostics = [], []
            for run in runs:
                start, end = int(run[0]), int(run[-1]) + 1
                vm = None if vis_master is None else vis_master[start:end]
                vs = None if vis_slave is None else vis_slave[start:end]
                cm = None if conf_master is None else conf_master[start:end]
                cs = None if conf_slave is None else conf_slave[start:end]
                fused, diag = _fuse_segment(master_frames[start:end], slave_frames[start:end], opts, vm, vs, cm, cs)
                frames.extend(fused)
                diagnostics.append(diag)
            merged = dict(diagnostics[0], frames=len(frames), segments=len(runs))
            for key in ("depth_outlier_frames", "occluded_master_joints", "occluded_slave_joints", "conf_2d_weighted_joints"):
                merged[key] = sum(d[key] for d in diagnostics)
            return frames, merged
    return _fuse_segment(master_frames, slave_frames, opts, vis_master, vis_slave, conf_master, conf_slave)
