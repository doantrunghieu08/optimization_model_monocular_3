"""Verify _SEQ_VIS_CACHE in fusion_pipeline/executor.py is bit-exact and skips redundant ray-casting."""
import copy
import json
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

import fusion_pipeline.executor as fe
from fusion_pipeline.executor import run_fusion

ROOT = Path(__file__).resolve().parents[1]


def _make_pose(t, shift=0.0):
    base = {
        "pelvis": [0.0 + shift, 0.0, 2.5],
        "left_hip": [-0.1 + shift, 0.0, 2.5],
        "right_hip": [0.1 + shift, 0.0, 2.5],
        "spine": [0.0 + shift, 0.2, 2.5],
        "neck": [0.0 + shift, 0.45, 2.5],
        "head": [0.0 + shift, 0.60, 2.5],
        "left_shoulder": [-0.2 + shift, 0.42, 2.5],
        "right_shoulder": [0.2 + shift, 0.42, 2.5],
        "left_elbow": [-0.35 + shift, 0.25 + 0.02 * np.sin(t), 2.48],
        "right_elbow": [0.35 + shift, 0.25, 2.52],
        "left_wrist": [-0.45 + shift, 0.10 + 0.03 * np.cos(t), 2.45],
        "right_wrist": [0.45 + shift, 0.10, 2.55],
        "left_knee": [-0.12 + shift, -0.45, 2.52],
        "right_knee": [0.12 + shift, -0.45, 2.48],
        "left_ankle": [-0.12 + shift, -0.88, 2.55],
        "right_ankle": [0.12 + shift, -0.88, 2.45],
    }
    return {k: [float(v[0]), float(v[1]), float(v[2])] for k, v in base.items()}


def _setup_fixture(tmp_path):
    pre_dir = tmp_path / "preprocess"
    pose_dir = tmp_path / "pose"
    (pose_dir / "keypoints3d").mkdir(parents=True)
    (pose_dir / "metadata").mkdir(parents=True)
    pre_dir.mkdir(parents=True)

    K = [[1000.0, 0.0, 500.0], [0.0, 1000.0, 500.0], [0.0, 0.0, 1.0]]
    for cam in ("cam1", "cam2"):
        (pre_dir / f"data_{cam}.json").write_text(json.dumps({"intrinsics_estimation": K, "offset": 0}), encoding="utf-8")

    for t in range(1, 7):
        cam1 = _make_pose(t, shift=0.0)
        cam2 = _make_pose(t, shift=0.03)
        face1 = {"nose": [0.0, 0.58, 2.42], "left_eye": [-0.03, 0.61, 2.44], "right_eye": [0.03, 0.61, 2.44]}
        face2 = {"nose": [0.03, 0.58, 2.42], "left_eye": [0.0, 0.61, 2.44], "right_eye": [0.06, 0.61, 2.44]}
        (pose_dir / "keypoints3d" / f"pose_data_{t}.json").write_text(
            json.dumps({"camera1": cam1, "camera2": cam2, "camera1_face": face1, "camera2_face": face2}),
            encoding="utf-8",
        )
        (pose_dir / "metadata" / f"pose_data_{t}.json").write_text(
            json.dumps({"source_frames": {"camera1": t - 1, "camera2": t - 1}}),
            encoding="utf-8",
        )

    cfg = yaml.safe_load((ROOT / "configs" / "pipeline.yml").read_text(encoding="utf-8"))
    cfg["paths"]["preprocess_output_dir"] = str(pre_dir)
    cfg["paths"]["pose_output_dir"] = str(pose_dir)
    cfg["paths"]["keypoints3d_map"] = str(ROOT / cfg["paths"]["keypoints3d_map"])
    cfg["paths"]["keypoints2d_map"] = str(ROOT / cfg["paths"]["keypoints2d_map"])
    cfg["paths"]["segmentation"] = str(ROOT / cfg["paths"]["segmentation"])
    cfg["inputs"] = {
        "cam1_pkl": str(tmp_path / "c1.pkl"),
        "cam2_pkl": str(tmp_path / "c2.pkl"),
        "camera1_video": str(tmp_path / "c1.mp4"),
        "camera2_video": str(tmp_path / "c2.mp4"),
        "ground_truth_dir": str(tmp_path / "gt"),
        "target_person": "aria01",
    }
    cfg["fusion"]["occlusion"]["enabled"] = False
    cfg["fusion"]["aotr"]["enabled"] = True
    return cfg, pose_dir


def _snapshot_dir(d: Path):
    return {
        str(p.relative_to(d)): json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(d.rglob("*.json"))
    }


def test_seq_vis_cache_bit_exact_and_reused(tmp_path):
    base_cfg, pose_dir = _setup_fixture(tmp_path)
    variants = [
        ("convex_l2", {}),
        ("convex_l2", {"use_prior": False}),
        ("convex_l2", {"lambda_accel": 0.0}),
        ("naive", {}),
    ]

    # 1) Uncached reference (clear cache before every variant)
    ref_snaps = []
    for i, (m, ov) in enumerate(variants):
        fe._SEQ_VIS_CACHE.clear()
        c = copy.deepcopy(base_cfg)
        c["fusion"]["method"] = m
        if ov:
            c["fusion"][m].update(ov)
        out_dir = tmp_path / f"ref_{i}"
        c["paths"]["fused_output_dir"] = str(out_dir)
        run_fusion(c)
        ref_snaps.append(_snapshot_dir(out_dir))

    # 2) Cached back-to-back run (exact ablation loop pattern)
    fe._SEQ_VIS_CACHE.clear()
    with mock.patch.object(fe, "run_phase3_pipeline", wraps=fe.run_phase3_pipeline) as spy:
        for i, (m, ov) in enumerate(variants):
            c = copy.deepcopy(base_cfg)
            c["fusion"]["method"] = m
            if ov:
                c["fusion"][m].update(ov)
            out_dir = tmp_path / f"cached_{i}"
            c["paths"]["fused_output_dir"] = str(out_dir)
            run_fusion(c)
            assert _snapshot_dir(out_dir) == ref_snaps[i], f"Mismatch on variant {i} ({m}, {ov})"
        # 6 frames computed ONCE on variant 0, 0 times on variants 1..3!
        assert spy.call_count == 6, f"Expected 6 phase3 calls (1 pass), got {spy.call_count}"

        # 3) Cache invalidation when occlusion tau changes
        c = copy.deepcopy(base_cfg)
        c["fusion"]["method"] = "convex_l2"
        c["fusion"]["occlusion"]["tau"] = float(c["fusion"]["occlusion"]["tau"]) + 0.01
        c["paths"]["fused_output_dir"] = str(tmp_path / "invalidated")
        run_fusion(c)
        assert spy.call_count == 12, f"Expected cache miss after tau change, got {spy.call_count}"
