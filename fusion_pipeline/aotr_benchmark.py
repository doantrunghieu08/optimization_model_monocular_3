"""Independent benchmark identity and AOTR activation checks.

Standard-library only: usable by the existing brute-force runner without
bringing neural models or evaluation labels into the fusion stages.
"""
import hashlib
import json
from pathlib import Path

LEGACY_PROTOCOL = "no_gt_v10_master_only_postopt"
# v3: sequence stability also covers the real two-view AOTR path.
# Invalidate results where enabled acceleration control was silently skipped.
AOTR_REVISION = "aotr_fk_trustregion_v3_all_evidence_stable"
PARTWISE_REVISION = "partwise_temporal_mlp_v2_segmented"
NAIVE_REVISION = "naive_kabsch_average_v1"
ADAPTIVE_NAIVE_REVISION = "adaptive_naive_conf_jitter_v1"
CONVEX_L2_REVISION = "convex_l2_banded_fk_v1"
MUC_REVISION = "muc_aaai25_precomputed_v1"   # model/infer revision of the npz goes into settings["muc"]
KINEO_REVISION = "kineo_gvhmr_precomputed_v1"   # the Kineo commit of the npz goes into settings["kineo"]
SEQUENCE_METHODS = ("partwise", "naive", "adaptive_naive", "convex_l2", "muc", "kineo")  # replace camera1 after the per-frame AOTR pass


ROOT = Path(__file__).resolve().parents[1]  # relative mask paths: same base as evaluation_pipeline


def fusion_method(config):
    return str(config.get("fusion", {}).get("method", "aotr")).strip().lower()


def identity_mask_exclusions(id_mask):
    """Frames the evaluator drops: {pkl stem: {person: [frame ids]}}.

    Mirrors evaluation_pipeline._identity_excluded_ids: the mask files are merged by
    pkl stem (a later file wins) and a frame is dropped when margin > margin_mm. Only
    this set changes the scores, so rebuilding a mask with the same dropped frames (new
    "source" path, other margins below the threshold) keeps the protocol. A missing or
    unreadable mask file is returned in `problems` instead of raising.
    """
    paths = id_mask["path"] if isinstance(id_mask["path"], (list, tuple)) else [id_mask["path"]]
    margin = float(id_mask.get("margin_mm", 10.0))
    merged, problems = {}, []
    for raw in paths:
        path = Path(raw)
        if not path.is_absolute():
            path = ROOT / path
        try:
            merged.update(json.loads(path.read_text(encoding="utf-8")).get("margins", {}))
        except (OSError, ValueError, AttributeError) as exc:
            problems.append(f"{raw}: {type(exc).__name__}")
    excluded = {}
    for stem, per_person in merged.items():
        for person, frames in (per_person or {}).items():
            try:
                ids = sorted(int(fid) for fid, value in frames.items() if float(value) > margin)
            except (AttributeError, TypeError, ValueError) as exc:
                problems.append(f"{stem}/{person}: {type(exc).__name__}")
                continue
            if ids:
                excluded.setdefault(str(stem), {})[str(person).lower()] = ids
    return excluded, problems


def aotr_enabled(config):
    return bool(config.get("fusion", {}).get("aotr", {}).get("enabled", False))


def evaluation_protocol(config):
    if not aotr_enabled(config):
        return LEGACY_PROTOCOL
    # A cached result is reusable only with exactly the same AOTR settings.
    inputs = config.get("inputs", {})
    person = str(inputs.get("target_person", "aria01")).strip().lower()
    if person in {"aria1", "aria_1", "aria-1"}:
        person = "aria01"
    elif person in {"aria2", "aria_2", "aria-2"}:
        person = "aria02"
    heights = inputs.get("person_heights", {})
    heights_lower = {str(k).strip().lower(): v for k, v in heights.items()} if isinstance(heights, dict) else {}
    p_val = heights_lower.get(person) if heights_lower else None
    height = p_val.get("height_m") if isinstance(p_val, dict) else p_val
    if height is None:
        height = inputs.get("person_height_m")
    settings = {
        "aotr": config["fusion"]["aotr"],
        "target_person": person,
        "person_height_m": height,
    }
    occ_cfg = config.get("fusion", {}).get("occlusion", {})
    if isinstance(occ_cfg, dict) and occ_cfg.get("multi_person", False):
        settings["occlusion"] = {
            "multi_person": True,
            "tau": float(occ_cfg.get("tau", 0.05)),
            "inter_person_tau": float(occ_cfg.get("inter_person_tau", 0.15)),
            "inter_person_radius_m": float(occ_cfg.get("inter_person_radius_m", 0.045)),
            "inter_person_min_hits": int(occ_cfg.get("inter_person_min_hits", 3)),
        }
    method = fusion_method(config)
    revision = AOTR_REVISION
    if method == "partwise":
        revision = PARTWISE_REVISION
        pw_cfg = dict(config["fusion"].get("partwise", {}))
        wm = pw_cfg.get("weight_model")
        if isinstance(wm, dict) and isinstance(wm.get("path"), str) and wm["path"].strip():
            wm_path = Path(wm["path"]) if Path(wm["path"]).is_absolute() else ROOT / wm["path"]
            wm_sha = hashlib.sha256(wm_path.read_bytes()).hexdigest()[:16] if wm_path.is_file() else "missing"
            pw_cfg["weight_model"] = {**wm, "_file_sha256": wm_sha}
        settings["partwise"] = pw_cfg
    elif method == "naive":
        revision = NAIVE_REVISION
        naive_cfg = config["fusion"].get("naive", {})
        settings["naive"] = {"master_weight": float(naive_cfg.get("master_weight", 0.5))}
        if naive_cfg.get("use_aotr_stability", False):  # absent when off: old caches stay valid
            settings["naive"]["use_aotr_stability"] = True
    elif method == "adaptive_naive":
        revision = ADAPTIVE_NAIVE_REVISION
        settings["adaptive_naive"] = config["fusion"].get("adaptive_naive", {})
    elif method == "convex_l2":
        revision = CONVEX_L2_REVISION
        settings["convex_l2"] = config["fusion"].get("convex_l2", {})
    elif method == "muc":
        revision = MUC_REVISION
        # pred_path / expect_* differ per pair; the model tag (checkpoint, infer revision) is the identity.
        settings["muc"] = {k: v for k, v in config["fusion"].get("muc", {}).items()
                           if k != "pred_path" and not k.startswith("expect_")}
    elif method == "kineo":
        revision = KINEO_REVISION   # as for muc: the pair's own paths and tracks are not the identity
        settings["kineo"] = {k: v for k, v in config["fusion"].get("kineo", {}).items()
                             if k != "pred_path" and not k.startswith("expect_")}
    # Excluding identity-swapped frames changes the metrics: never reuse unmasked caches.
    id_mask = config.get("evaluation", {}).get("identity_mask")
    if id_mask and id_mask.get("path"):
        # The CONTENT counts too: a rebuilt mask that drops other frames scores differently,
        # even under the same file name, so results cached with the old mask are stale.
        excluded, problems = identity_mask_exclusions(id_mask)
        settings["identity_mask"] = {
            "path": str(id_mask["path"]), "margin_mm": id_mask.get("margin_mm", 10.0),
            "excluded_frames_sha256": hashlib.sha256(
                json.dumps(excluded, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "unreadable": problems,
        }
    # Scoring definition changes the numbers: joint set and MPJPE alignment are part of the identity.
    ev = config.get("evaluation", {})
    if ev.get("joint_set", "priority1") != "priority1" or ev.get("mpjpe_alignment", "frame") != "frame":
        settings["scoring"] = {"joint_set": ev.get("joint_set", "priority1"),
                               "mpjpe_alignment": ev.get("mpjpe_alignment", "frame"),
                               "harmony4d_colmap_extrinsics_v1": True}
    from evaluation_pipeline.extrinsics import ext_enabled
    if ext_enabled():  # EXT=1: GT moved into the camera frame with COLMAP extrinsics
        settings.setdefault("scoring", {"joint_set": ev.get("joint_set", "priority1")})
        settings["scoring"]["mpjpe_alignment"] = "colmap_extrinsics"
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256((revision + ":" + payload).encode("utf-8")).hexdigest()[:12]
    return f"{LEGACY_PROTOCOL}__{revision}__{digest}"


def report_csv_name(config):
    if aotr_enabled(config):
        method = fusion_method(config)
        prefix = method if method in SEQUENCE_METHODS else "aotr"
        return f"brute_force_report_{prefix}_" + evaluation_protocol(config).rsplit("__", 1)[-1] + ".csv"
    return "brute_force_report.csv"


def cache_compatible(record, expected_protocol):
    return bool(record) and record.get("protocol") == expected_protocol


def verify_aotr_execution(config):
    """Reject mislabeled results, missing fusion runs and all-fallback runs.

    3D ground truth is not accessed. Diagnostics must have been written
    by the active fusion stage for the CURRENT camera pair.
    """
    if not aotr_enabled(config):
        return None
    report = Path(config["paths"]["fused_output_dir"]) / "aotr_diagnostics.json"
    if not report.is_file():
        raise RuntimeError(
            "AOTR was enabled in config, but aotr_diagnostics.json is absent. "
            "Fusion did not execute AOTR; cannot label these metrics as AOTR."
        )
    summary = json.loads(report.read_text(encoding="utf-8"))
    if fusion_method(config) == "partwise":
        return _verify_partwise(config, summary)
    if fusion_method(config) == "naive":
        return _verify_naive(config, summary)
    if fusion_method(config) == "adaptive_naive":
        return _verify_adaptive_naive(config, summary)
    if fusion_method(config) == "convex_l2":
        return _verify_convex_l2(config, summary)
    if fusion_method(config) in ("muc", "kineo"):
        return _verify_precomputed(config, summary, fusion_method(config))
    frames = int(summary.get("frames", 0))
    corrected = int(summary.get("corrected_frames", 0))
    fallbacks = int(summary.get("fallback_frames", 0))
    if summary.get("mode") != "aotr" or frames <= 0:
        raise RuntimeError("AOTR output diagnostics are invalid: " + str(summary))
    if fallbacks >= frames:
        raise RuntimeError(
            "All AOTR frames fell back to Master; this is not an AOTR benchmark. "
            f"Reasons: {summary.get('reason_counts', {})}. "
            "Fix input/intrinsics/synchronization before benchmarking."
        )
    stability_enabled = bool(
        config["fusion"]["aotr"].get("sequence_stability", {}).get("enabled", False)
    )
    stability_status = summary.get("sequence_stability", {}).get("status")
    if stability_enabled and stability_status not in {"applied", "unchanged"}:
        raise RuntimeError(
            "AOTR sequence stability was enabled but did not run: "
            + str(summary.get("sequence_stability", {}))
        )
    return summary


def _verify_partwise(config, summary):
    """Partwise replaces camera1 for every frame; its own diagnostics must exist and match."""
    report = Path(config["paths"]["fused_output_dir"]) / "partwise_diagnostics.json"
    if summary.get("mode") != "partwise" or not report.is_file():
        raise RuntimeError("fusion.method=partwise but partwise diagnostics are missing: " + str(summary))
    diag = json.loads(report.read_text(encoding="utf-8"))
    if int(diag.get("frames", 0)) <= 0 or int(diag["frames"]) != int(summary.get("frames", -1)):
        raise RuntimeError("Partwise diagnostics do not cover the current pair: " + str(diag))
    stab_enabled = bool(config["fusion"].get("partwise", {}).get("sequence_stability", {}).get("enabled", True))
    status = diag.get("sequence_stability", {}).get("status")
    if stab_enabled and status not in {"applied", "unchanged"}:
        raise RuntimeError("Partwise sequence stability was enabled but did not run: " + str(diag))
    return summary


def _verify_naive(config, summary):
    """Naive baseline replaces camera1 for every frame; its diagnostics must cover the current pair."""
    report = Path(config["paths"]["fused_output_dir"]) / "naive_diagnostics.json"
    if summary.get("mode") != "naive" or not report.is_file():
        raise RuntimeError("fusion.method=naive but naive diagnostics are missing: " + str(summary))
    diag = json.loads(report.read_text(encoding="utf-8"))
    if int(diag.get("frames", 0)) <= 0 or int(diag["frames"]) != int(summary.get("frames", -1)):
        raise RuntimeError("Naive diagnostics do not cover the current pair: " + str(diag))
    status = diag.get("sequence_stability", {}).get("status")
    if config["fusion"].get("naive", {}).get("use_aotr_stability", False) and status not in {"applied", "unchanged"}:
        raise RuntimeError("Naive use_aotr_stability was set but the stability pass did not run: " + str(diag))
    return summary


def _verify_adaptive_naive(config, summary):
    """adaptive_naive replaces camera1; it must cover the pair, align some frames and run AOTR's stability
    unless fusion.adaptive_naive.use_aotr_stability=false (ablation), in which case it must NOT run."""
    report = Path(config["paths"]["fused_output_dir"]) / "adaptive_naive_diagnostics.json"
    if summary.get("mode") != "adaptive_naive" or not report.is_file():
        raise RuntimeError("fusion.method=adaptive_naive but its diagnostics are missing: " + str(summary))
    diag = json.loads(report.read_text(encoding="utf-8"))
    frames = int(diag.get("frames", 0))
    if frames <= 0 or frames != int(summary.get("frames", -1)):
        raise RuntimeError("adaptive_naive diagnostics do not cover the current pair: " + str(diag))
    if int(diag.get("fallback_frames", frames)) >= frames:
        raise RuntimeError("All adaptive_naive frames fell back to Master: " + str(diag.get("reason_counts")))
    # Same rule as the executor (executor.py, adaptive_naive branch): AOTR's stability pass runs only when
    # fusion.adaptive_naive.use_aotr_stability (default true) AND fusion.aotr.sequence_stability.enabled.
    use_stab = bool(config["fusion"].get("adaptive_naive", {}).get("use_aotr_stability", True))
    stab_enabled = use_stab and bool(config["fusion"]["aotr"].get("sequence_stability", {}).get("enabled", False))
    status = diag.get("sequence_stability", {}).get("status")
    if stab_enabled and status not in {"applied", "unchanged"}:
        raise RuntimeError("adaptive_naive sequence stability did not run: " + str(diag))
    if not use_stab and status != "disabled":
        raise RuntimeError("adaptive_naive use_aotr_stability=false but the stability pass ran: " + str(diag))
    return summary


def _verify_convex_l2(config, summary):
    """convex_l2 replaces camera1 for every frame; its own diagnostics must exist and match."""
    report = Path(config["paths"]["fused_output_dir"]) / "convex_l2_diagnostics.json"
    if summary.get("mode") != "convex_l2" or not report.is_file():
        raise RuntimeError("fusion.method=convex_l2 but convex_l2 diagnostics are missing: " + str(summary))
    diag = json.loads(report.read_text(encoding="utf-8"))
    if int(diag.get("frames", 0)) <= 0 or int(diag["frames"]) != int(summary.get("frames", -1)):
        raise RuntimeError("convex_l2 diagnostics do not cover the current pair: " + str(diag))
    return summary


def _verify_precomputed(config, summary, method):
    """muc / kineo replace camera1 for every frame from their precomputed pair file; diagnostics must match."""
    report = Path(config["paths"]["fused_output_dir"]) / f"{method}_diagnostics.json"
    if summary.get("mode") != method or not report.is_file():
        raise RuntimeError(f"fusion.method={method} but {method} diagnostics are missing: " + str(summary))
    diag = json.loads(report.read_text(encoding="utf-8"))
    if int(diag.get("frames", 0)) <= 0 or int(diag["frames"]) != int(summary.get("frames", -1)):
        raise RuntimeError(f"{method} diagnostics do not cover the current pair: " + str(diag))
    return summary
