"""Convert AthletePose3D 3D GT to the Harmony4D ``processed_data/poses3d`` layout.

Input : ``<clip>_h36m.npy`` (N, 17, 3), H36M-17 joints, millimetres, lab/world frame.
        AthletePose3D GT always holds exactly one person (the athlete).
Output: ``<out>/<clip>/processed_data/poses3d/00001.npy ... NNNNN.npy``, one file per clip frame
        (``00001.npy`` = clip frame 0, the loader convention). Each file is ``np.save`` of
        ``{person: (17, 4) float64}``: COCO-17 x, y, z in METRES + a 4th column that is
        1 for a present joint and 0 for a missing one (its x, y, z are NaN).

COCO <- H36M (verified on Axel_1_cam_1: reprojecting these joints onto ``<clip>_coco.npy``
gives a median of 0.26 px on the 12 limbs and 0.3 px on the nose; swapping left/right gives 58 px):
    0 nose <- 9 | 5 l_sho <- 11 | 6 r_sho <- 14 | 7 l_elb <- 12 | 8 r_elb <- 15
    9 l_wri <- 13 | 10 r_wri <- 16 | 11 l_hip <- 4 | 12 r_hip <- 1 | 13 l_knee <- 5
    14 r_knee <- 2 | 15 l_ank <- 6 | 16 r_ank <- 3
COCO 1-4 (eyes, ears) have no H36M joint (the AthletePose3D COCO 2D GT has them NaN too),
so they are written as NaN with the 4th column 0. A frame with no finite joint is written as
``{}`` (no person in that frame) so the numbering stays continuous.

Frame offset: ``00001.npy`` is clip frame 0, i.e. frame ``source_start_frame`` of the
uncut video named in ``<clip>.json``. Run WHAM on the clip video, or add that offset.
``processed_data/poses3d_source.json`` records the source, the joint map and that offset.

Usage (numpy only, so it can run isolated on downloaded data):
    venv311/bin/python -I preprocessing_data/athletepose3d_to_poses3d.py \\
        ~/Downloads/.../Axel_1_cam_1_h36m.npy --out inputs/athletepose3d
    # a directory is searched recursively for *_h36m.npy; --overwrite replaces old frames
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

H36M_SUFFIX = "_h36m.npy"
DEFAULT_PERSON = "aria01"
COCO17_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]
# COCO-17 index -> H36M-17 index; COCO 1-4 (eyes, ears) are absent.
COCO_FROM_H36M = {0: 9, 5: 11, 6: 14, 7: 12, 8: 15, 9: 13, 10: 16,
                  11: 4, 12: 1, 13: 5, 14: 2, 15: 6, 16: 3}
UNIT_TO_M = {"mm": 1e-3, "m": 1.0}
# Median left thigh (COCO 11-13) of an adult, metres: a wrong --unit lands far outside.
THIGH_RANGE_M = (0.2, 0.8)
FRAME_FILE = re.compile(r"^\d+\.npy$")


def h36m_to_coco17(h36m: np.ndarray, unit: str = "mm") -> np.ndarray:
    """(N, 17, 3) H36M-17 -> (N, 17, 4) COCO-17 in metres; column 3 = 1 present, 0 missing (NaN)."""
    h36m = np.asarray(h36m, dtype=np.float64)
    if h36m.ndim != 3 or h36m.shape[1:] != (17, 3):
        raise ValueError(f"expected H36M-17 array (N, 17, 3), got {h36m.shape}")
    if unit not in UNIT_TO_M:
        raise ValueError(f"unit must be one of {sorted(UNIT_TO_M)}, got {unit!r}")
    out = np.full((len(h36m), 17, 4), np.nan)
    for coco, h in COCO_FROM_H36M.items():
        out[:, coco, :3] = h36m[:, h] * UNIT_TO_M[unit]
    valid = np.isfinite(out[..., :3]).all(-1)
    out[~valid, :3] = np.nan
    out[..., 3] = valid.astype(np.float64)
    return out


def check_scale(coco: np.ndarray, unit: str) -> float:
    """Median left-thigh length (m); raises when it is not human-sized (wrong --unit)."""
    thigh = np.linalg.norm(coco[:, 11, :3] - coco[:, 13, :3], axis=-1)
    thigh = thigh[np.isfinite(thigh)]
    if not len(thigh):
        raise ValueError("no frame has both left hip and left knee; cannot check the unit")
    med = float(np.median(thigh))
    lo, hi = THIGH_RANGE_M
    if not lo <= med <= hi:
        raise ValueError(f"median thigh length {med:.4g} m is outside {lo}-{hi} m: "
                         f"the input is probably not in {unit!r} (use --unit)")
    return med


def clip_name(h36m_path: Path) -> str:
    name = h36m_path.name
    if not name.endswith(H36M_SUFFIX):
        raise ValueError(f"{h36m_path}: expected a file named <clip>{H36M_SUFFIX}")
    return name[: -len(H36M_SUFFIX)]


def read_clip_meta(h36m_path: Path) -> dict:
    """Fields of <clip>.json next to the GT (camera, fps, source frames); {} when absent."""
    meta_path = h36m_path.with_name(clip_name(h36m_path) + ".json")
    if not meta_path.is_file():
        return {}
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    keep = ("type", "cam", "video_width", "video_height", "fps",
            "source_file", "source_start_frame", "source_end_frame")
    return {k: meta[k] for k in keep if k in meta}


def convert_clip(h36m_path: Path, out_root: Path, person: str = DEFAULT_PERSON,
                 unit: str = "mm", overwrite: bool = False) -> dict:
    """Write <out_root>/<clip>/processed_data/poses3d/NNNNN.npy; returns a summary dict."""
    h36m_path = Path(h36m_path)
    clip = clip_name(h36m_path)
    h36m = np.load(h36m_path, allow_pickle=False)
    coco = h36m_to_coco17(h36m, unit)
    thigh = check_scale(coco, unit)

    poses_dir = Path(out_root) / clip / "processed_data" / "poses3d"
    old = [p for p in poses_dir.glob("*.npy") if FRAME_FILE.match(p.name)] if poses_dir.is_dir() else []
    if old and not overwrite:
        raise FileExistsError(f"{poses_dir} already has {len(old)} frame file(s); pass --overwrite")
    for p in old:  # no stale frames from a longer earlier run
        p.unlink()
    poses_dir.mkdir(parents=True, exist_ok=True)

    empty = 0
    for i, frame in enumerate(coco):
        has_joint = bool(frame[:, 3].any())
        empty += not has_joint
        np.save(poses_dir / f"{i + 1:05d}.npy", {person: frame} if has_joint else {})

    meta = read_clip_meta(h36m_path)
    missing = [COCO17_NAMES[j] for j in range(17) if not coco[:, j, 3].any()]
    summary = {
        "dataset": "AthletePose3D",
        "source": str(h36m_path.resolve()),
        "person": person,
        "frames": len(coco),
        "files": f"00001.npy..{len(coco):05d}.npy (00001.npy = clip frame 0)",
        "empty_frames": empty,
        "output": "COCO-17 x, y, z [m] + valid (1 present, 0 missing = NaN)",
        "input_unit": unit,
        "coco_from_h36m": {COCO17_NAMES[c]: h for c, h in COCO_FROM_H36M.items()},
        "missing_joints": missing,
        "median_thigh_m": round(thigh, 4),
        "clip_frame0_in_source_video": meta.get("source_start_frame"),
        "clip_meta": meta,
    }
    with (poses_dir.parent / "poses3d_source.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    summary["poses_dir"] = str(poses_dir)
    return summary


def find_inputs(paths: List[Path]) -> List[Path]:
    """Expand directories to their *_h36m.npy files (recursive); refuse duplicate clip names."""
    found: List[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            hits = sorted(p.rglob("*" + H36M_SUFFIX))
            if not hits:
                raise FileNotFoundError(f"no *{H36M_SUFFIX} under {p}")
            found.extend(hits)
        elif p.is_file():
            clip_name(p)
            found.append(p)
        else:
            raise FileNotFoundError(p)
    seen: Dict[str, Path] = {}
    for p in found:
        other = seen.setdefault(clip_name(p), p)
        if other != p:
            raise ValueError(f"clip name {clip_name(p)!r} appears twice: {other} and {p}")
    return found


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+", type=Path,
                    help=f"<clip>{H36M_SUFFIX} file(s) or folder(s) searched recursively")
    ap.add_argument("--out", type=Path, required=True,
                    help="root folder; writes <out>/<clip>/processed_data/poses3d/")
    ap.add_argument("--person", default=DEFAULT_PERSON, help=f"person key (default {DEFAULT_PERSON})")
    ap.add_argument("--unit", choices=sorted(UNIT_TO_M), default="mm", help="unit of the input (default mm)")
    ap.add_argument("--overwrite", action="store_true", help="replace existing NNNNN.npy frame files")
    args = ap.parse_args(argv)

    for path in find_inputs(args.inputs):
        s = convert_clip(path, args.out, person=args.person, unit=args.unit, overwrite=args.overwrite)
        offset = s["clip_frame0_in_source_video"]
        print(f"{path.name}: {s['frames']} frames -> {s['poses_dir']} "
              f"(missing {', '.join(s['missing_joints']) or 'none'}; empty frames {s['empty_frames']}; "
              f"thigh {s['median_thigh_m']} m"
              + (f"; 00001.npy = source frame {offset}" if offset is not None else "") + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
