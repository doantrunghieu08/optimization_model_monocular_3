"""Controlled 3D-only training experiments on an existing prepared v4 dataset.

No split changes, no confidence2D fabrication, no GT in inference. Oracle results
use train GT and are diagnostic feasible solutions, never deployable predictions.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml

from fusion_pipeline.partwise import FEATURE_NAMES, fuse_partwise
from train_v4 import (BODY, atomic_json, centered, fit, pa_errors,
                      torch_fuse, torch_pa_loss, training_config, training_geometry,
                      training_options, validation)


def aggregate(rows):
    actions = sorted({r["action"] for r in rows})
    return {key: float(np.mean([np.mean([r[key] for r in rows if r["action"] == a]) for a in actions]))
            for key in rows[0] if key != "action"}


def errors(pred, pair):
    inds = [pair["names"].index(n) for n in BODY]
    pred, target = pred[:, inds], pair["target"][:, inds]
    return dict(pa_mm=float(pa_errors(pred, target).mean() * 1000),
                mpjpe_mm=float(np.linalg.norm(pred - target, axis=-1).mean() * 1000))


def audit_forward(pairs, config, model):
    """Measure the old surrogate gap and residual postprocessing gap at fixed weights."""
    raw_cfg = copy.deepcopy(config)
    raw_cfg["sequence_stability"] = {"enabled": False}
    raw_cfg.setdefault("multi_person", {})["static_camera_orientation"] = False
    is_mlp = model["type"] == "sym_mlp"
    stages = ("matched_raw", "full_inference") if is_mlp else ("legacy", "matched_raw", "full_inference")
    rows, scores = [], {name: [] for name in stages}
    w = ({k: torch.tensor(model[k]) for k in ("W1", "b1", "W2")}
         if model["type"] == "sym_mlp" else torch.tensor(model["weights"]))
    std = torch.tensor(model["std"])
    raw_cfg.setdefault("training", {})["temporal_half_window"] = model.get("temporal_half_window", 0)
    active = np.asarray(model.get("active_features", [True] * len(FEATURE_NAMES)))
    for i, p in enumerate(pairs):
        # Match exported inactive features even if the input has extra signals.
        pp = dict(p, features=np.where(active, p["features"], 0).astype(np.float32))
        prepared = p.get("inference_inputs")
        if prepared is not None:
            pp["fusion_geometry"] = prepared[0]
        with torch.no_grad():
            old = None if is_mlp else torch_fuse(pp, w, std).numpy()
            matched = torch_fuse(pp, w, std, raw_cfg).numpy()
        raw, diag = fuse_partwise(p["M"], p["S"], dict(raw_cfg, weight_model=model),
                                  vis_master=p.get("vis_master"), vis_slave=p.get("vis_slave"), _prepared=prepared)
        full, _ = fuse_partwise(p["M"], p["S"], dict(config, weight_model=model),
                                vis_master=p.get("vis_master"), vis_slave=p.get("vis_slave"), _prepared=prepared)
        arrays = [centered(np.array([[f[n] for n in p["names"]] for f in seq]), p["names"])
                  for seq in (raw, full)]
        actual_raw, actual_full = arrays
        inds = [p["names"].index(n) for n in BODY]
        rows.append(dict(action=p["action"],
                         matched_to_raw_mm=float(np.linalg.norm(matched[:, inds] - actual_raw[:, inds], axis=-1).mean() * 1000),
                         raw_to_full_mm=float(np.linalg.norm(actual_raw[:, inds] - actual_full[:, inds], axis=-1).mean() * 1000),
                         max_matched_to_raw_mm=float(np.abs(matched - actual_raw).max() * 1000),
                         gated_fraction=diag["swap_gated_frames"] / len(p["M"])))
        if old is not None:
            rows[-1]["legacy_to_raw_mm"] = float(np.linalg.norm(old[:, inds] - actual_raw[:, inds], axis=-1).mean() * 1000)
        predictions = {"legacy": old, "matched_raw": actual_raw, "full_inference": actual_full}
        for name in stages:
            pred = predictions[name]
            scores[name].append(dict(action=p["action"], **errors(pred, p)))
        if (i + 1) % 16 == 0 or i + 1 == len(pairs):
            print(f"Forward audit {i + 1}/{len(pairs)}", flush=True)
    max_error = max(r["max_matched_to_raw_mm"] for r in rows)
    if max_error > 0.005:
        raise AssertionError(f"Training/inference raw parity failed: {max_error} mm")
    return dict(gap=aggregate(rows), max_coordinate_gap_mm=max_error,
                metrics={name: aggregate(values) for name, values in scores.items()})


def oracle_diagnostic(pairs, config, steps=100):
    """Fit independent logits on TRAIN only; a feasible reference, not a proven bound."""
    if any(p["split"] != "train" for p in pairs):
        raise ValueError("Oracle diagnostics may only optimize train data")
    cfg = copy.deepcopy(config)
    cfg["sequence_stability"] = {"enabled": False}
    cfg.setdefault("naive_reference", {})["sequence_stability"] = {"enabled": False}
    cfg.setdefault("multi_person", {})["static_camera_orientation"] = False
    cfg["multi_person"]["learned_visibility_rules"] = False
    opts = training_options(cfg)
    rows, equal_rows = [], []
    for i, p in enumerate(pairs):
        geometry = training_geometry(p, cfg)
        logits = torch.nn.Parameter(torch.zeros((*p["features"].shape[:2], 1)))
        pp = dict(p, features=logits, fusion_geometry=geometry)
        inds = [p["names"].index(n) for n in BODY]
        target = torch.as_tensor(p["target"][:, inds])
        optimizer = torch.optim.Adam([logits], lr=0.1)
        best_score, best = float("inf"), None
        for _ in range(steps + 1):
            optimizer.zero_grad()
            pred = torch_fuse(pp, torch.ones(1), torch.ones(1), cfg)
            loss = torch_pa_loss(pred[:, inds], target) + opts["mpjpe_weight"] * torch.linalg.vector_norm(
                pred[:, inds] - target, dim=-1).mean()
            score = float(loss.detach())
            if _ == 0:
                equal_rows.append(dict(action=p["action"], **errors(pred.detach().numpy(), p)))
            if score < best_score:
                best_score, best = score, pred.detach().numpy().copy()
            if _ == steps:
                break
            loss.backward()
            optimizer.step()
        rows.append(dict(action=p["action"], **errors(best, p)))
        print(f"Oracle train segment {i + 1}/{len(pairs)}", flush=True)
    naive = validation(pairs, None, cfg, method="naive")
    return dict(metrics=aggregate(rows), equal_raw=aggregate(equal_rows), naive=naive,
                steps=steps, segments=len(rows),
                scope="TRAIN GT only; local optimization of independent bone/frame logits; not a guaranteed optimum; no stability")


VARIANTS = {
    "matched_rules": (True, [], 0.25),
    "A_no_occ": (False, ["d_occ_joint", "d_occ_torso"], 0.25),
    "B_occ": (False, [], 0.25),
    "C_occ_mp1": (False, [], 1.0),
    "sym_mlp": (True, [], 0.25),
    "temporal_mlp": (True, [], 0.25),
}


def run_ablation(pairs, config, output, epochs=20, lr=0.01, variants=None, identity=""):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for name in variants or VARIANTS:
        cfg = copy.deepcopy(config)
        rules, disabled, mp_weight = VARIANTS[name]
        cfg.setdefault("multi_person", {})["learned_visibility_rules"] = rules
        cfg.setdefault("training", {}).update(disabled_features=disabled, mpjpe_weight=mp_weight)
        cfg["training"].update(model_type="sym_mlp" if name in {"sym_mlp", "temporal_mlp"} else "linear",
                               hidden_dim=16, temporal_half_window=2 if name == "temporal_mlp" else 0)
        # Config + source digest also invalidate resume after a code update.
        digest = hashlib.sha256(identity.encode() + Path(__file__).read_bytes()
                                + Path(__file__).with_name("train_v4.py").read_bytes()
                                + Path(__file__).with_name("fusion_pipeline").joinpath("partwise.py").read_bytes()).hexdigest()
        out = output / name
        last = json.loads((out / "last.json").read_text()) if (out / "last.json").exists() else None
        print(f"Starting {name}: epochs <= {epochs}, lr={lr}", flush=True)
        fit(pairs, cfg, out, epochs=epochs, lr=lr,
            resume=out / last["checkpoint"] if last else None, identity=digest)
        model = json.loads((out / "best_weights.json").read_text())
        val = [p for p in pairs if p["split"] == "val"]
        # Re-read exported weights and validate, rather than trusting history alone.
        per_action = []
        for action in sorted({p["action"] for p in val}):
            group = [p for p in val if p["action"] == action]
            m = validation(group, model, cfg)
            baseline = validation(group, None, cfg, method="naive")
            per_action.append(dict(action=action, pa_mm=m["pa_mm"], mpjpe_mm=m["mpjpe_mm"],
                                   pa_gain_mm=baseline["pa_mm"] - m["pa_mm"],
                                   mpjpe_gain_mm=baseline["mpjpe_mm"] - m["mpjpe_mm"]))
        actual = aggregate(per_action)
        np.testing.assert_allclose([actual["pa_mm"], actual["mpjpe_mm"]],
                                   [model["val_mpjpe_mm"], model["val_sequence_mpjpe_mm"]], atol=0.002, rtol=0)
        results.append(dict(variant=name, epoch=model["epoch"], pa_mm=actual["pa_mm"],
                            mpjpe_mm=actual["mpjpe_mm"], beats_naive=model["val_beats_naive"],
                            pa_gain_vs_naive_mm=model["val_pa_gain_vs_naive_mm"],
                            mpjpe_gain_vs_naive_mm=model["val_mpjpe_gain_vs_naive_mm"],
                            mpjpe_weight=mp_weight, learned_visibility_rules=rules,
                            model_type=model["type"],
                            parameter_count=sum(np.asarray(model[k]).size for k in
                                                (("W1", "b1", "W2") if model["type"] == "sym_mlp" else ("weights",))),
                            active_features=model["active_features"]))
        atomic_json(out / "per_action.json", per_action)
        atomic_json(output / "summary.json", results)
        print(json.dumps(results[-1]), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--protocol", help="Original protocol.json; preserves the original config")
    parser.add_argument("--config", default="configs/pipeline.yml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--audit-weights")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--oracle-steps", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0 or args.oracle_steps < 0:
        parser.error("epochs/lr must be positive; oracle-steps must be non-negative")
    if args.audit_only and not (args.audit_weights or args.oracle_steps):
        parser.error("--audit-only requires --audit-weights or --oracle-steps")
    torch.set_num_threads(1)
    print("Loading prepared data:", args.prepared, flush=True)
    pairs, _ = joblib.load(args.prepared)
    # Also accept compact caches: one contiguous array per sequence, rather than one per joint/frame.
    for p in pairs:
        for key in ("M", "S"):
            if isinstance(p[key], np.ndarray):
                p[key] = [dict(zip(p["names"], frame)) for frame in p[key]]
    print(f"Loaded {len(pairs)} segments, {sum(len(p['M']) for p in pairs)} directed segment frames", flush=True)
    digest = hashlib.sha256()
    with open(args.prepared, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    identity = digest.hexdigest()
    config = (json.loads(Path(args.protocol).read_text(encoding="utf-8"))["config"] if args.protocol
              else training_config(yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "experiment_protocol.json", dict(
        prepared=str(Path(args.prepared).resolve()), prepared_sha256=identity,
        config=config, epochs=args.epochs, lr=args.lr,
        variants=args.variants, train_actions=sorted({p["action"] for p in pairs if p["split"] == "train"}),
        val_actions=sorted({p["action"] for p in pairs if p["split"] == "val"}),
        limitation="Validation experiments, no independent test claim; gradient excludes stability/static orientation"))
    if args.audit_weights:
        model = json.loads(Path(args.audit_weights).read_text(encoding="utf-8"))
        audit = audit_forward([p for p in pairs if p["split"] == "val"], config, model)
        atomic_json(output / "forward_audit.json", audit)
        print(json.dumps(audit), flush=True)
    if args.oracle_steps:
        # One deterministic segment per train action gives a bounded diagnostic workload.
        train = {}
        for p in pairs:
            if p["split"] == "train":
                train.setdefault(p["action"], p)
        oracle = oracle_diagnostic(list(train.values()), config, args.oracle_steps)
        atomic_json(output / "oracle_train.json", oracle)
    if not args.audit_only:
        run_ablation(pairs, config, output, args.epochs, args.lr, args.variants, identity)


if __name__ == "__main__":
    main()
