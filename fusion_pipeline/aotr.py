"""AOTR: training-free, master-asymmetric, observability-aware trust-region fusion.

Experimental. Ground truth is NEVER read here. The second view supplies a
candidate *bone orientation*, not an unconditional 3D replacement.
The measured decrease is in a geometric surrogate, NOT guaranteed MPJPE.
"""
from collections import defaultdict
import math
import numpy as np

from fusion_pipeline.correction import (
    PARENT_JOINTS, apply_similarity, estimate_bidirectional_similarity,
)

# Do not treat copied wrist->hand or ankle->foot COCO aliases as new 2D evidence.
DIRECT_2D = {
    "head", "neck", "pelvis", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle",
}
TORSO = ("pelvis", "neck", "left_shoulder", "right_shoulder", "left_hip", "right_hip")


def _unit(vec):
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else None


def _intrinsics(K):
    if K is None:
        return None
    a = np.asarray(K, dtype=float)
    if a.shape != (3, 3) or not np.isfinite(a).all() or a[0, 0] <= 0 or a[1, 1] <= 0:
        return None
    return a


def _observations(kps, K, names, min_confidence):
    if K is None or not isinstance(kps, dict):
        return {}
    result = {}
    for joint in names:
        if joint not in DIRECT_2D:
            continue
        kp = kps.get(joint)
        if kp is None:
            continue
        arr = np.asarray(kp, dtype=float).reshape(-1)
        if arr.size < 3 or not np.isfinite(arr[:3]).all():
            continue
        confidence = float(np.clip(arr[2], 0.0, 1.0))
        if confidence >= min_confidence:
            result[joint] = (arr[:2], confidence)
    return result


def _project(point, K):
    p = np.asarray(point, dtype=float)
    if not np.isfinite(p).all() or p[2] <= 1e-5:
        return None
    uvw = K @ p
    uv = uvw[:2] / uvw[2]
    if not np.isfinite(uv).all():
        return None
    return uv


def _jacobian(point, K):
    p = np.asarray(point, dtype=float)
    x, y, z = p
    if z <= 1e-5:
        return None
    f = float(np.sqrt(K[0, 0] * K[1, 1]))
    # Normalized image error, measured in roughly angular units.
    return np.array([
        [K[0, 0] / (f * z), 0., -K[0, 0] * x / (f * z*z)],
        [0., K[1, 1] / (f * z), -K[1, 1] * y / (f * z*z)],
    ])


def _huber_norm(r, delta):
    norm = float(np.linalg.norm(r))
    return 0.5 * norm * norm if norm <= delta else delta * (norm - 0.5 * delta)


def _ordered_bones(master):
    children = defaultdict(list)
    for child, parent in PARENT_JOINTS.items():
        if child in master and parent in master:
            children[parent].append(child)
    order = []
    seen = set()

    def visit(parent):
        for child in children.get(parent, []):
            if child not in seen:
                seen.add(child)
                order.append((child, parent))
                visit(child)
    for root in ("pelvis", "neck"):
        visit(root)
    # Missing roots must not cause an infinite traversal or silent data loss.
    for child, parent in PARENT_JOINTS.items():
        if child not in seen and child in master and parent in master:
            seen.add(child)
            order.append((child, parent))
    return order


def _trust_region_1d(cost, max_iter, initial_radius):
    """Bounded 1D trust-region using true/predicted merit reduction.

    Multiple starts prevent a local optimum near KEEP from automatically
    vetoing an otherwise beneficial full correction.
    """
    baseline = float(cost(0.0))
    best_x, best_cost = 0.0, baseline
    evaluations = 1
    for start in (0.0, 0.5, 1.0):
        x = start
        y = float(cost(x))
        evaluations += 1
        radius = float(np.clip(initial_radius, 0.05, 0.5))
        for _ in range(max_iter):
            h = min(0.02, radius * 0.3)
            left = max(0.0, x - h)
            right = min(1.0, x + h)
            if right - left < 1e-7:
                break
            yl, yr = float(cost(left)), float(cost(right))
            evaluations += 2
            # Derivatives from a local quadratic model fitted at three points.
            if left < x < right:
                g = (yr - yl) / (right - left)
                curvature = 2.0 * (((yr - y)/(right-x)) - ((y-yl)/(x-left))) / (right-left)
            else:
                g = (yr - yl) / (right - left)
                curvature = 0.0
            if curvature > 1e-12:
                step = -g / curvature
            else:
                step = -radius if g > 0 else radius
            step = float(np.clip(step, -radius, radius))
            proposal = float(np.clip(x + step, 0.0, 1.0))
            step = proposal - x
            if abs(step) < 1e-6:
                break
            trial = float(cost(proposal))
            evaluations += 1
            predicted = -g*step - 0.5*curvature*step*step
            actual = y-trial
            rho = actual / predicted if predicted > 1e-13 else -np.inf
            if actual > 1e-12 and rho > 0.1:
                x, y = proposal, trial
            if rho < 0.25:
                radius *= 0.5
            elif rho > 0.75 and abs(step) >= 0.8*radius:
                radius = min(1.0, 2.0*radius)
            if radius < 1e-4:
                break
        if y < best_cost:
            best_x, best_cost = x, y
    return best_x, best_cost, evaluations


PRIMARY_LIMB_JOINTS = frozenset({
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
})


def _median_cross_view_bone_angle(M, S, R21, bones, vis_m, vis_s):
    vis_angles, all_angles = [], []
    for child, parent in bones:
        if child not in PRIMARY_LIMB_JOINTS:
            continue
        um = _unit(M[child] - M[parent])
        us = _unit(R21 @ (S[child] - S[parent]))
        if um is None or us is None:
            continue
        ang = float(np.degrees(np.arccos(np.clip(float(um @ us), -1.0, 1.0))))
        all_angles.append(ang)
        if vis_m.get(child, True) and vis_s.get(child, True):
            vis_angles.append(ang)
    sample = vis_angles if len(vis_angles) >= 3 else all_angles
    return float(np.median(sample)) if sample else 0.0


def _fallback_transform_from_prev(M, S, prev_transform, vis_m, vis_s):
    """Reuse rotation from recent clean frame; refit translation from visible joints or pelvis."""
    if not prev_transform or prev_transform[0] is None or prev_transform[1] is None:
        return None, None
    _, R12, _ = prev_transform[0]
    R12 = np.asarray(R12, dtype=float)
    if R12.shape != (3, 3) or not np.isfinite(R12).all():
        return None, None
    vis_pts = [j for j in M if vis_m.get(j, True) and vis_s.get(j, True)]
    ref_pts = vis_pts if vis_pts else ([j for j in ("pelvis", "neck") if j in M] or list(M)[:3])
    mu_m = np.mean([M[j] for j in ref_pts], axis=0)
    mu_s = np.mean([S[j] for j in ref_pts], axis=0)
    t12 = (1.0, R12, mu_s - R12 @ mu_m)
    R21 = R12.T
    t21 = (1.0, R21, -R21 @ t12[2])
    return t12, t21


def optimize_aotr(
    master, slave, observations_master=None, observations_slave=None,
    K_master=None, K_slave=None, vis_master=None, vis_slave=None,
    config=None, prev_master=None, prev_slave=None,
    prev_prev_master=None, prev_prev_slave=None,
    prev_transform=None,
):
    """Return (master-frame fused pose, diagnostics).

    FAIL CLOSED on invalid alignment or missing independent 2D support.
    Only the master pose is written; slave remains unchanged.
    """
    cfg = dict(config or {})
    M = {j: np.asarray(v, dtype=float) for j, v in master.items()}
    S = {j: np.asarray(v, dtype=float) for j, v in slave.items()}
    output_master = {j: list(np.asarray(v, dtype=float)) for j, v in master.items()}
    details = {
        "status": "fallback", "reason": "", "alignment_median_m": None,
        "alignment_q75_m": None, "accepted_bones": [], "joint_selection": {
            j: "KEEP" for j in M
        }, "cost_before": None, "cost_after": None,
        "evaluations": 0, "observations": 0,
    }

    def fallback(reason):
        details["reason"] = reason
        return output_master, details

    if M.keys() != S.keys() or not all(np.isfinite(x).all() and x.shape == (3,) for x in list(M.values()) + list(S.values())):
        return fallback("invalid_input")
    K1, K2 = _intrinsics(K_master), _intrinsics(K_slave)
    min_conf = float(cfg.get("min_2d_confidence", 0.35))
    valid_vis1 = vis_master or {}
    valid_vis2 = vis_slave or {}
    obs1 = _observations(observations_master, K1, M, min_conf)
    obs2 = _observations(observations_slave, K2, M, min_conf)
    obs1 = {j: o for j, o in obs1.items() if valid_vis1.get(j, True)}
    obs2 = {j: o for j, o in obs2.items() if valid_vis2.get(j, True)}
    common_obs = set(obs1) & set(obs2)
    details["observations"] = len(common_obs)
    if K1 is None or K2 is None or len(common_obs) < int(cfg.get("min_correspondences", 4)):
        reason = "missing_intrinsics" if K1 is None or K2 is None else "insufficient_2d_correspondences"
        if cfg.get("missing_2d_mode", "fail_closed") == "3d_surrogate":
            # Explicit evidence mode; never fabricate image measurements.
            from fusion_pipeline.aotr_3d import optimize_aotr_3d
            return optimize_aotr_3d(
                master, slave, vis_master=vis_master, vis_slave=vis_slave,
                config=cfg, prev_master=prev_master, prev_slave=prev_slave,
                prev_prev_master=prev_prev_master, prev_prev_slave=prev_prev_slave,
                prev_transform=prev_transform,
            )
        return fallback(reason)
    details["evidence_mode"] = "two_view_2d"

    anchors = [j for j in TORSO if j in M and valid_vis1.get(j, True) and valid_vis2.get(j, True)]
    used_temporal_alignment = False
    t12 = t21 = None
    align_fail_reason = None
    if len(anchors) < 3:
        align_fail_reason = "insufficient_torso_anchors"
    else:
        centered = np.array([M[j] for j in anchors])
        if np.linalg.matrix_rank(centered - centered.mean(axis=0), tol=1e-5) < 2:
            align_fail_reason = "degenerate_torso_alignment"
        else:
            t12, t21, inliers = estimate_bidirectional_similarity(
                M, S, anchors, threshold=float(cfg.get("ransac_threshold_m", 0.06)),
                max_combos=int(cfg.get("ransac_max_combos", 100)),
            )
            if len(inliers) < 3:
                align_fail_reason = "insufficient_alignment_inliers"
            else:
                errors = [float(np.linalg.norm(apply_similarity(M[j], t12) - S[j])) for j in anchors]
                median, q75 = float(np.median(errors)), float(np.percentile(errors, 75))
                details.update(alignment_median_m=median, alignment_q75_m=q75)
                if median > float(cfg.get("alignment_median_max_m", 0.12)) or q75 > float(cfg.get("alignment_q75_max_m", 0.18)):
                    align_fail_reason = "unreliable_alignment"

    if align_fail_reason is not None:
        t12 = t21 = None
        if bool(cfg.get("temporal_alignment_fallback", False)):
            t12, t21 = _fallback_transform_from_prev(M, S, prev_transform, valid_vis1, valid_vis2)
        if t12 is None:
            return fallback(align_fail_reason)
        used_temporal_alignment = True
        details["alignment_source"] = "temporal_fallback"
    else:
        details["alignment_source"] = "torso_ransac"
        details["_transform"] = (t12, t21)

    bones = _ordered_bones(M)
    R21 = t21[1]
    max_cv_angle = cfg.get("max_cross_view_bone_angle_deg")
    if max_cv_angle is not None:
        med_ang = _median_cross_view_bone_angle(M, S, R21, bones, valid_vis1, valid_vis2)
        details["median_cross_view_bone_angle_deg"] = med_ang
        if med_ang > float(max_cv_angle):
            return fallback("cross_view_pose_mismatch")
    directions = {}
    lengths = {}
    for child, parent in bones:
        vm = M[child] - M[parent]
        vs = R21 @ (S[child] - S[parent])
        um, us = _unit(vm), _unit(vs)
        if um is None or us is None or float(um @ us) < float(cfg.get("min_bone_direction_cos", -0.80)):
            continue
        lengths[child] = float(np.linalg.norm(vm))
        directions[child] = (um, us)
    if not directions:
        return fallback("no_valid_bone_candidates")

    # Sensitivity includes both views in the master frame.
    R12 = t12[1]
    eigen_ratio = float(cfg.get("observability_ratio", 0.10))
    null_projectors = {}
    for joint in M:
        rows = []
        for obs, point, K, rot in (
            (obs1, M[joint], K1, np.eye(3)),
            (obs2, apply_similarity(M[joint], t12), K2, R12),
        ):
            if joint not in obs:
                continue
            J = _jacobian(point, K)
            if J is not None:
                rows.append(np.sqrt(obs[joint][1]) * J @ rot)
        if not rows:
            null_projectors[joint] = np.eye(3)
            continue
        A = np.vstack(rows)
        _, sv, vt = np.linalg.svd(A, full_matrices=True)
        cutoff = max(1e-8, eigen_ratio * float(sv[0])) if len(sv) else 1e-8
        rank = int(np.count_nonzero(sv > cutoff))
        null_basis = vt[rank:, :]
        null_projectors[joint] = null_basis.T @ null_basis

    prior_weak = float(cfg.get("observed_prior_weight", 1e-4))
    prior_strong = float(cfg.get("unobserved_prior_weight", 3e-3))
    huber_delta = float(cfg.get("huber_delta_normalized", 0.008))
    min_gain = float(cfg.get("minimum_cost_reduction", 1e-7))

    # ponytail: subtree-incremental scalar energy; exact math of reconstruct()+energy() without 60k dict/numpy loops
    names = list(M)
    j_idx = {j: i for i, j in enumerate(names)}
    n_j = len(names)
    bones_idx = [(j_idx[c], j_idx[p]) for c, p in bones]
    M_list = [(float(M[j][0]), float(M[j][1]), float(M[j][2])) for j in names]
    is_pelvis = [j == "pelvis" for j in names]
    N_flat = [tuple(float(v) for v in null_projectors[j].ravel()) for j in names]

    inv_f1 = 1.0 / math.sqrt(float(K1[0, 0] * K1[1, 1]))
    inv_f2 = 1.0 / math.sqrt(float(K2[0, 0] * K2[1, 1]))
    k1 = tuple(float(v) for v in K1.ravel())
    k2 = tuple(float(v) for v in K2.ravel())
    obs1_arr = [(float(obs1[j][0][0]), float(obs1[j][0][1]), float(obs1[j][1])) if j in obs1 else None for j in names]
    obs2_arr = [(float(obs2[j][0][0]), float(obs2[j][0][1]), float(obs2[j][1])) if j in obs2 else None for j in names]

    s12 = float(t12[0])
    sR12 = s12 * np.asarray(t12[1], dtype=float)
    tr12 = np.asarray(t12[2], dtype=float)
    sr = tuple(float(v) for v in sR12.ravel())
    tx2, ty2, tz2 = float(tr12[0]), float(tr12[1]), float(tr12[2])

    subtrees = []
    for b_pos, (c_i, _) in enumerate(bones_idx):
        moved = {c_i}
        for c2, p2 in bones_idx[b_pos + 1:]:
            if p2 in moved:
                moved.add(c2)
        subtrees.append(tuple(sorted(moved)))

    def _joint_term(i, px, py, pz, qx, qy, qz):
        val = 0.0
        o1 = obs1_arr[i]
        if o1 is not None:
            if pz <= 1e-5:
                return None
            w = k1[6] * px + k1[7] * py + k1[8] * pz
            u = (k1[0] * px + k1[1] * py + k1[2] * pz) / w
            v = (k1[3] * px + k1[4] * py + k1[5] * pz) / w
            if not (math.isfinite(u) and math.isfinite(v)):
                return None
            du, dv = (u - o1[0]) * inv_f1, (v - o1[1]) * inv_f1
            rn = math.sqrt(du * du + dv * dv)
            val += o1[2] * (0.5 * rn * rn if rn <= huber_delta else huber_delta * (rn - 0.5 * huber_delta))
        o2 = obs2_arr[i]
        if o2 is not None:
            if qz <= 1e-5:
                return None
            w = k2[6] * qx + k2[7] * qy + k2[8] * qz
            u = (k2[0] * qx + k2[1] * qy + k2[2] * qz) / w
            v = (k2[3] * qx + k2[4] * qy + k2[5] * qz) / w
            if not (math.isfinite(u) and math.isfinite(v)):
                return None
            du, dv = (u - o2[0]) * inv_f2, (v - o2[1]) * inv_f2
            rn = math.sqrt(du * du + dv * dv)
            val += o2[2] * (0.5 * rn * rn if rn <= huber_delta else huber_delta * (rn - 0.5 * huber_delta))
        if not is_pelvis[i]:
            mx, my, mz = M_list[i]
            dx, dy, dz = px - mx, py - my, pz - mz
            nf = N_flat[i]
            nx = nf[0] * dx + nf[1] * dy + nf[2] * dz
            ny = nf[3] * dx + nf[4] * dy + nf[5] * dz
            nz = nf[6] * dx + nf[7] * dy + nf[8] * dz
            ox, oy, oz = dx - nx, dy - ny, dz - nz
            val += prior_strong * (nx * nx + ny * ny + nz * nz) + prior_weak * (ox * ox + oy * oy + oz * oz)
        return val

    base_p = list(M_list)
    base_q = [
        (sr[0] * px + sr[1] * py + sr[2] * pz + tx2,
         sr[3] * px + sr[4] * py + sr[5] * pz + ty2,
         sr[6] * px + sr[7] * py + sr[8] * pz + tz2)
        for px, py, pz in base_p
    ]
    j_costs = [0.0] * n_j
    initial_cost = 0.0
    for i in range(n_j):
        t_val = _joint_term(i, *base_p[i], *base_q[i])
        if t_val is None:
            return fallback("invalid_baseline_projection")
        j_costs[i] = t_val
        initial_cost += t_val
    if not math.isfinite(initial_cost) or initial_cost >= 1e8:
        return fallback("invalid_baseline_projection")

    alphas = {}
    current_cost = initial_cost
    max_iter = int(cfg.get("trust_max_iter", 12))
    radius = float(cfg.get("trust_initial_radius", 0.25))
    # Ablation of step 5: a fixed blend for every supported bone (None = optimized, default).
    fixed_alpha = cfg.get("fixed_alpha")
    fixed_alpha = None if fixed_alpha is None else float(np.clip(float(fixed_alpha), 0.0, 1.0))
    accepted = []
    evaluations = 1
    for b_pos, (child, parent) in enumerate(bones):
        if child not in directions:
            continue
        # Require independent Slave 2D. If Master is visibly occluded, the
        # Slave view can still rescue the bone (with a null-space penalty).
        # Do not treat a missing Master observation as occlusion by itself.
        if child not in obs2 or (child not in obs1 and valid_vis1.get(child, True)):
            continue
        c_i, p_i = bones_idx[b_pos]
        sub = subtrees[b_pos]
        um, us = directions[child]
        umx, umy, umz = float(um[0]), float(um[1]), float(um[2])
        usx, usy, usz = float(us[0]), float(us[1]), float(us[2])
        length_c = float(lengths[child])
        ppx, ppy, ppz = base_p[p_i]
        cpx, cpy, cpz = base_p[c_i]
        const_cost = current_cost - sum(j_costs[k] for k in sub)

        def _shift(alpha):
            a = float(alpha)
            om = 1.0 - a
            vx = om * umx + a * usx
            vy = om * umy + a * usy
            vz = om * umz + a * usz
            vn = math.sqrt(vx * vx + vy * vy + vz * vz)
            if vn > 1e-9:
                sc = length_c / vn
                lx, ly, lz = vx * sc, vy * sc, vz * sc
            else:
                lx, ly, lz = umx * length_c, umy * length_c, umz * length_c
            return (ppx + lx) - cpx, (ppy + ly) - cpy, (ppz + lz) - cpz

        def probe(alpha):
            dx, dy, dz = _shift(alpha)
            qx_d = sr[0] * dx + sr[1] * dy + sr[2] * dz
            qy_d = sr[3] * dx + sr[4] * dy + sr[5] * dz
            qz_d = sr[6] * dx + sr[7] * dy + sr[8] * dz
            total = const_cost
            for k in sub:
                bpx, bpy, bpz = base_p[k]
                bqx, bqy, bqz = base_q[k]
                t_val = _joint_term(k, bpx + dx, bpy + dy, bpz + dz, bqx + qx_d, bqy + qy_d, bqz + qz_d)
                if t_val is None:
                    return 1e9
                total += t_val
            return total

        if fixed_alpha is None:
            alpha, best, n_eval = _trust_region_1d(probe, max_iter, radius)
        else:  # ablation: no trust-region search and no "accept only if the cost decreases"
            alpha, best, n_eval = fixed_alpha, float(probe(fixed_alpha)), 1
        evaluations += n_eval
        gain = current_cost - best
        if alpha > 1e-5 and (fixed_alpha is not None or gain > min_gain):
            alphas[child] = alpha
            dx, dy, dz = _shift(alpha)
            qx_d = sr[0] * dx + sr[1] * dy + sr[2] * dz
            qy_d = sr[3] * dx + sr[4] * dy + sr[5] * dz
            qz_d = sr[6] * dx + sr[7] * dy + sr[8] * dz
            new_sub_cost = 0.0
            for k in sub:
                bpx, bpy, bpz = base_p[k]
                bqx, bqy, bqz = base_q[k]
                npx, npy, npz = bpx + dx, bpy + dy, bpz + dz
                nqx, nqy, nqz = bqx + qx_d, bqy + qy_d, bqz + qz_d
                base_p[k] = (npx, npy, npz)
                base_q[k] = (nqx, nqy, nqz)
                t_val = _joint_term(k, npx, npy, npz, nqx, nqy, nqz)
                j_costs[k] = t_val
                new_sub_cost += t_val
            current_cost = const_cost + new_sub_cost
            evaluations += 1
            accepted.append({"joint": child, "alpha": round(alpha, 6),
                             "cost_gain": round(gain, 10)})

    pose = {names[i]: np.array(base_p[i], dtype=float) for i in range(n_j)} if accepted else M
    # Preserve exact Master bits for joints with no meaningful displacement.
    # FK arithmetic alone can introduce 1e-16 numerical differences in KEEP.
    for j in M:
        if float(np.linalg.norm(pose[j] - M[j])) <= 1e-10:
            pose[j] = M[j].copy()
    # Report inherited motion explicitly: KEEP never secretly changes.
    for j, p in pose.items():
        moved = float(np.linalg.norm(p - M[j])) > 1e-7
        if j in alphas:
            details["joint_selection"][j] = "CORRECT"
        elif moved:
            details["joint_selection"][j] = "PROPAGATE"
    details["accepted_bones"] = accepted
    details["evaluations"] = evaluations
    details["cost_before"] = initial_cost
    details["cost_after"] = current_cost if accepted else initial_cost
    details["status"] = "corrected" if accepted else "unchanged"
    details["reason"] = "objective_improved" if accepted else "no_supported_improvement"
    # The raw master is returned exactly when no bone has been corrected.
    return ({j: pose[j].tolist() for j in M} if accepted else output_master), details
