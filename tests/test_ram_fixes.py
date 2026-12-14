"""Minimal checks for RAM-waste fixes in compat, pose_pipeline, and fusion_pipeline."""
from unittest import mock

import numpy as np
import torch

import compat
import fusion_pipeline.executor as fe
from pose_pipeline.executor import select_person_frames, slice_person_frames


def _gvhmr_no_verts(t=6):
    return {
        "smpl_params_incam": {
            "body_pose": torch.zeros((t, 63), dtype=torch.float32),
            "global_orient": torch.zeros((t, 3), dtype=torch.float32),
            "transl": torch.zeros((t, 3), dtype=torch.float32),
            "betas": torch.zeros((t, 10), dtype=torch.float32),
        },
        "frame_ids": np.arange(t, dtype=int),
    }


def test_gvhmr_payload_does_not_synthesize_or_pin_verts():
    raw = _gvhmr_no_verts(6)
    with mock.patch.object(compat, "smpl_verts_from_params", side_effect=AssertionError("must not synthesize")) as spy:
        pl = compat.resolve_person_payload(raw)
    assert spy.call_count == 0
    assert pl["verts"] is None and pl["verts_cam"] is None
    assert "verts_cam" not in raw


def test_select_and_slice_person_frames_skip_verts_and_preserve_1d_betas():
    verts = np.zeros((10, 6890, 3), dtype=np.float32)
    person = {
        "pose": np.arange(10 * 72, dtype=np.float32).reshape(10, 72),
        "trans": np.zeros((10, 3), dtype=np.float32),
        "betas": np.arange(10, dtype=np.float32),  # 1D with len == T == 10
        "verts": verts,
        "verts_cam": verts,
    }
    sel = select_person_frames(person, [0, 2, 4])
    assert "verts" not in sel and "verts_cam" not in sel
    assert sel["pose"].shape == (3, 72)
    assert sel["betas"].shape == (10,) and np.array_equal(sel["betas"], person["betas"])

    sl = slice_person_frames(person, 2, 4)
    assert "verts" not in sl and "verts_cam" not in sl
    assert sl["pose"].shape == (4, 72)
    assert sl["betas"].shape == (10,)


def test_merge_person_tracks_preserves_verts_alias():
    v1 = np.zeros((3, 4, 3), dtype=np.float32)
    v2 = np.ones((2, 4, 3), dtype=np.float32)
    c1 = {"frame_ids": np.array([0, 1, 2]), "pose": np.zeros((3, 72)), "verts": v1, "verts_cam": v1}
    c2 = {"frame_ids": np.array([3, 4]), "pose": np.ones((2, 72)), "verts": v2, "verts_cam": v2}
    merged = compat._merge_person_tracks([c1, c2])
    assert merged["verts"].shape == (5, 4, 3)
    assert merged["verts"] is merged["verts_cam"]


def test_synth_verts_cache_is_lru_bounded(monkeypatch):
    fe._SYNTH_VERTS_CACHE.clear()
    monkeypatch.setenv("VERTS_CACHE_SIZE", "2")
    calls = []

    def fake_synth(pose, trans, betas):
        calls.append(len(pose))
        return np.zeros((len(pose), 4, 3), dtype=np.float32)

    monkeypatch.setattr(fe, "smpl_verts_from_params", fake_synth)
    p = {"pose": np.zeros((3, 72)), "trans": np.zeros((3, 3)), "betas": np.zeros((3, 10))}
    fe._get_or_synth_verts(p, cache_key=("cam1", 0, 0, "t"))
    fe._get_or_synth_verts(p, cache_key=("cam2", 0, 0, "t"))
    # Touch cam1 -> cam2 becomes LRU and is evicted when cam3 arrives
    fe._get_or_synth_verts(p, cache_key=("cam1", 0, 0, "t"))
    fe._get_or_synth_verts(p, cache_key=("cam3", 0, 0, "t"))
    assert len(fe._SYNTH_VERTS_CACHE) == 2
    assert ("cam1", 0, 0, "t") in fe._SYNTH_VERTS_CACHE
    assert ("cam3", 0, 0, "t") in fe._SYNTH_VERTS_CACHE
    assert len(calls) == 3
    fe._SYNTH_VERTS_CACHE.clear()
