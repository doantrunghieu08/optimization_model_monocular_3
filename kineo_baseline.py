"""Method kineo: one Kineo result file per ordered camera pair, made here or on another machine.

Kineo (https://github.com/bkhnk48/kineo-BK) calibrates the two cameras from GVHMR's 2D keypoints and triangulates
them. It has its own pixi environment (Linux or Windows, no macOS), so it does not run inside the evaluator: it writes

    <--kineo-pred>/<sequence>_<master>_<slave>.npz        (kineo/pipeline/stages/pose3d_npz_export.py)

for every person at once, in the Master camera frame, and fusion_pipeline/kineo.py reads it.

  --kineo-repo DIR given: missing or outdated files are computed with that Kineo checkout.
  not given:              the files must already be there (made on another machine and copied).

Kineo gets what the other methods get: GVHMR's results and 2D keypoints, the same track-assoc file, no GT and no real
calibration. Its scale comes from GVHMR's depth. It reads only the size, frame count and frame times of the videos,
so blank videos are given to it, with one frame per GVHMR frame id: the real ones are not needed.

Settings (fusion.kineo in the pipeline config, or kineo@key=value): see DEFAULTS.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

import numpy as np

DEFAULTS = {
    "camera_init": True,        # start the calibration from GVHMR's 3D (--gvhmr-camera-init)
    "shared_intrinsics": True,  # one focal length for both cameras (--shared-intrinsics)
}
# "focal" (off by default, so not in DEFAULTS): fixed focal length of both cameras, as a share of the image diagonal
# (GVHMR's and Kineo's guess is 1.0). Kineo keeps it instead of refining it. Only with camera_init=false: the start from
# GVHMR's 3D is only right for GVHMR's own focal.
FOCAL_RANGE = (0.1, 5.0)
KINEO_CONFIG = "configs/demo/offline/gvhmr_keypoints_cpu_unmasked_npz.yaml"
TIMEOUT_S = 900   # of one Kineo run (it takes seconds): a run that hangs must not hold its worker for ever
FPS = 20   # of the blank videos and of --target-fps: equal, so Kineo frames are GVHMR frame ids
META_KEY = "comparison_meta"   # added to the npz files computed here
NEEDS_TRACK_ASSOC = ("method kineo pairs the people of the two cameras with track-assoc: set association.method: "
                     "track_assoc in the pipeline config, so that every method uses the same pairing")


def settings_of(cfg):
    """fusion.kineo -> the settings of a Kineo run; a misspelled key is an error, not a silent default."""
    cfg = dict(cfg or {})
    focal = cfg.pop("focal", None)
    unknown = sorted(set(cfg) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown kineo setting(s) {unknown}; use {sorted([*DEFAULTS, 'focal'])}")
    out = {**DEFAULTS, **cfg}
    bad = {k: v for k, v in out.items() if not isinstance(v, bool)}
    if bad:
        raise ValueError(f"kineo settings are true or false, got {bad}")
    if focal is not None:
        if isinstance(focal, bool) or not isinstance(focal, (int, float)) or not FOCAL_RANGE[0] <= focal <= FOCAL_RANGE[1]:
            raise ValueError(f"kineo focal is a share of the image diagonal ({FOCAL_RANGE[0]} to {FOCAL_RANGE[1]}, "
                             f"e.g. 0.4), got {focal!r}")
        if out["camera_init"]:
            raise ValueError(f"kineo focal needs camera_init=false: kineo@camera_init=false,focal={focal}")
        out["focal"] = float(focal)
    return out


def pair_npz(pred_dir, sequence, master, slave, settings=None):
    """The default settings give the plain name; another choice is added to it, so variants never mix."""
    changed = [f"{k}-{v}" for k, v in sorted((settings or DEFAULTS).items()) if v != DEFAULTS.get(k)]
    return Path(pred_dir) / ("_".join([sequence, master, slave]) + "".join(f"__{c}" for c in changed) + ".npz")


def tracks_of(pkl):
    """{track id: frame ids} of a GVHMR pkl."""
    from compat import load_joblib_compat
    return {str(k): np.asarray(v["frame_ids"]).astype(int).reshape(-1)
            for k, v in load_joblib_compat(pkl).items() if isinstance(v, dict) and "frame_ids" in v}


def _keypoint_files(pkl):
    files = sorted(Path(pkl).parent.glob("keypoints_2d_*.npz"))
    if not files:
        raise FileNotFoundError(f"Kineo needs GVHMR's 2D keypoints: no keypoints_2d_<track>.npz next to {pkl}")
    return files


def inputs_sha(pkls):
    """sha256 of what Kineo reads: {camera: pkl path} -> {camera: hash of the pkl and its 2D keypoints}."""
    out = {}
    for cam, pkl in pkls.items():
        h = hashlib.sha256()
        for f in [Path(pkl), *_keypoint_files(pkl)]:
            h.update(f.read_bytes())
        out[cam] = h.hexdigest()
    return out


def npz_meta(path):
    """What this module stored in a file it computed; {} for a file made by running Kineo by hand."""
    with np.load(str(path), allow_pickle=False) as z:
        return json.loads(str(z[META_KEY])) if META_KEY in z.files else {}


def kineo_commit(repo):
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def outdated(path, sha, commit=None):
    """Why an existing file cannot be used, or None. commit: only checked when Kineo can be run again."""
    meta = npz_meta(path)
    if not meta:
        return None   # made by hand: nothing to compare with (its cameras and tracks are checked when it is read)
    if meta["inputs_sha256"] != sha:
        return "made from other GVHMR results"
    if commit is not None and meta["kineo_commit"] != commit:
        return f"made with Kineo {meta['kineo_commit']}, the checkout is at {commit}"
    return None


def image_size(entry, pkl):
    """[W, H] of a camera of the brute config: its own keys, else twice the principal point of GVHMR's K."""
    size = entry.get("image_size") or (entry.get("intrinsic") or {}).get("image_size")
    if not size:
        from compat import load_joblib_compat
        K = next((v["K_fullimg"] for v in load_joblib_compat(pkl).values()
                  if isinstance(v, dict) and v.get("K_fullimg") is not None), None)
        if K is None:
            raise ValueError(f"image size of {entry['id']} unknown: add image_size: [W, H] to its config entry")
        K = np.asarray(K, float).reshape(-1, 3, 3)[0]
        size = [2 * K[0, 2], 2 * K[1, 2]]
    return int(round(size[0])), int(round(size[1]))


def _blank_video(path, size, n_frames):
    import cv2
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    if not w.isOpened():
        raise RuntimeError(f"OpenCV cannot write {path}")
    frame = np.zeros((size[1], size[0], 3), np.uint8)
    for _ in range(n_frames):
        w.write(frame)
    w.release()


def fixed_focal_config(base, work, sizes, focal):
    """A copy of Kineo's config `base` in `work` with the focal length given and kept: Kineo's own annotations_load stage
    reads it before the stage that would guess it, and no bundle adjustment pass refines it.
    sizes: [(W, H), ...] of the views, in the order of the videos."""
    import pickle
    import yaml
    cfg = yaml.safe_load(Path(base).read_text(encoding="utf-8"))
    stages = cfg["pipeline"]["stages"]
    passes = [s for s in stages.values() if s and s["_target_"].endswith(".BundleAdjustmentStage")]
    if not passes or "cameras_intrinsics" in stages:
        raise RuntimeError(f"{base}: not the config this was written for, the focal cannot be fixed there")
    for s in passes:
        s["runtime_cfg"]["optimize_focal_length"] = False
    views = []
    for i, (w, h) in enumerate(sizes):
        f = float(focal * np.hypot(w, h))
        views.append({"view_id": f"view_{i}", "frame_idx": 0, "K": [[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]],
                      "distortion_coefficients": [0.0] * 5, "distortion_model": "brown_conrady", "resolution_hw": [h, w]})
    with open(Path(work) / "cameras_intrinsics.pkl", "wb") as out:
        pickle.dump({"metadata": {"version": "1"}, "annotations": views}, out)
    load = "kineo.pipeline.stages.annotations_load.AnnotationsLoad"
    stages["cameras_intrinsics"] = {
        "_target_": load + "Stage", "name": "Fixed Focal Length", "order": 1,
        "runtime_cfg": {"_target_": load + "RuntimeConfig", "annotations_keys": ["cameras_intrinsics"],
                        "input_path_template": str(Path(work) / "{annotation_key}.pkl")}}
    path = Path(work) / "fixed_focal.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _run(cmd, timeout, **kwargs):
    """Exit code of cmd. After `timeout` seconds it is stopped with every process it started (pixi starts Python)."""
    p = subprocess.Popen(cmd, start_new_session=True, **kwargs)
    try:
        return p.wait(timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Kineo stopped: not finished after {timeout:g} s") from None
    finally:
        if p.poll() is None:   # also on Ctrl-C, which no longer reaches a process group of its own
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def _pixi():
    exe = shutil.which("pixi") or shutil.which("pixi", path=str(Path.home() / ".pixi" / "bin"))
    if not exe:
        raise SystemExit("--kineo-repo needs pixi (https://pixi.sh), which is not on this machine. On macOS, where "
                         "Kineo has no environment, make the files on Linux or Windows and pass only --kineo-pred.")
    return exe


def run_kineo(repo, out, sequence, cams, settings, store_dir, sha, commit):
    """Run Kineo on one ordered pair and write `out`. cams: [(camera, pkl, (W, H)), ...], the Master first.
    Kineo's output goes to <out>.log. Everything else is written in a scratch folder next to `out`."""
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix(".log")
    work = Path(tempfile.mkdtemp(prefix=f".{out.stem}.", dir=out.parent))
    try:
        n_frames = 1 + max(int(f.max()) for _, pkl, _ in cams for f in tracks_of(pkl).values())
        videos = []
        for cam, pkl, size in cams:
            d = work / "gvhmr" / cam   # Kineo writes hmr4d_results_*.pt here, never next to the inputs
            d.mkdir(parents=True)
            shutil.copy(pkl, d / "gvhmr_results.pkl")
            for f in _keypoint_files(pkl):
                shutil.copy(f, d / f.name)
            videos.append(work / f"{cam}.mp4")
            _blank_video(videos[-1], size, n_frames)
        config = KINEO_CONFIG
        if settings.get("focal") is not None:
            config = str(fixed_focal_config(Path(repo) / KINEO_CONFIG, work, [size for *_, size in cams],
                                            settings["focal"]))
        cmd = [_pixi(), "run", "--manifest-path", str(Path(repo).resolve() / "pyproject.toml"), "kineo-offline-gvhmr",
               "--config-file", config, "--gvhmr-dir", str(work / "gvhmr"),
               "--track-assoc-dir", str(Path(store_dir).resolve()), "--sequence-name", "pair",
               "--target-fps", str(FPS)]
        cmd += ["--gvhmr-camera-init"] if settings["camera_init"] else []
        cmd += ["--shared-intrinsics"] if settings["shared_intrinsics"] else []
        cmd += [str(v) for v in videos]
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        env["OUTPUT_ROOT_DIR"] = str(work / "out")
        env.setdefault("CONDA_OVERRIDE_CUDA", "12.8")   # Kineo's environment declares CUDA; this run is CPU only
        with open(log, "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n")
            f.flush()
            code = _run(cmd, TIMEOUT_S, cwd=repo, env=env, stdout=f, stderr=subprocess.STDOUT)
        made = list((work / "out").rglob("pose3d/pair.npz"))
        if code != 0 or len(made) != 1:
            lines = [x.split("\r")[-1].rstrip()[:300] for x in log.read_text("utf-8", errors="replace").split("\n")]
            tail = "\n    ".join([x for x in lines[1:] if x][-15:])   # lines[0] is the command
            raise RuntimeError(f"Kineo failed (exit code {code}). End of {log}:\n    {tail}")
        with np.load(made[0], allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        arrays[META_KEY] = np.array(json.dumps({"inputs_sha256": sha, "kineo_commit": commit, "settings": settings,
                                                "sequence": sequence}))
        tmp = work / "with_meta.npz"
        np.savez_compressed(tmp, **arrays)
        # Two workers may run the same pair at once: the first file is kept, so both score the same one.
        if not out.is_file() or outdated(out, sha, commit):
            os.replace(tmp, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def prepare_predictions(pred_dir, repo, units, settings_list, store_dir, pkl_of, log=print, may_fail=False):
    """Before any fusion: every file the units need exists and matches the GVHMR results, or stop.
    pkl_of(camera entry) -> pkl path. A pair on which Kineo itself fails is reported and becomes an error row;
    when it fails on all of them, stop: that is its installation, and no unit could be kept.
    may_fail: go on even then, the other methods are still scored (--kineo-may-fail)."""
    from track_assoc import get_or_create
    if repo and not (Path(repo) / KINEO_CONFIG).is_file():
        raise SystemExit(f"--kineo-repo {repo}: {KINEO_CONFIG} not found there (branch fix/moge-hf-repo-moved)")
    commit = kineo_commit(repo) if repo else None
    pairs = {(u["sequence"], u["A"]["id"], u["B"]["id"]): u for u in units}
    problems, usable, failed = [], 0, 0
    for (sequence, master, slave), u in pairs.items():
        pkls = {master: pkl_of(u["A"]), slave: pkl_of(u["B"])}
        sha = inputs_sha(pkls)
        for settings in settings_list:
            path = pair_npz(pred_dir, sequence, master, slave, settings)
            why = outdated(path, sha, commit) if path.is_file() else "missing"
            if why is None:
                log(f"[kineo] {path.name}: already there" + ("" if npz_meta(path) else " (made by hand)"))
                usable += 1
                continue
            if not repo:
                problems.append(f"{path}: {why}")
                continue
            log(f"[kineo] {path.name}: {why}, running Kineo...", flush=True)
            # Written by track-assoc for the other methods, or here; Kineo then reads that same file.
            store = get_or_create({c: Path(p) for c, p in pkls.items()}, store_dir).path.parent.parent
            cams = [(e["id"], pkls[e["id"]], image_size(e, pkls[e["id"]])) for e in (u["A"], u["B"])]
            try:
                run_kineo(repo, path, sequence, cams, settings, store, sha, commit)
                usable += 1
            except RuntimeError as exc:
                failed += 1
                log(f"[kineo] {path.name}: {exc}", flush=True)
                if path.is_file():   # never score the outdated file in its place
                    os.replace(path, path.with_suffix(".outdated.npz"))
    if failed and not usable and not may_fail:
        raise SystemExit(f"Kineo failed on every pair ({failed}), see its messages above: nothing was fused or scored. "
                         "Run the same command again once it is fixed, or remove kineo from --methods.")
    if problems:
        shown = "\n  ".join(problems[:10]) + (f"\n  ... {len(problems) - 10} more" if len(problems) > 10 else "")
        raise SystemExit(f"{len(problems)} Kineo file(s) cannot be used:\n  {shown}\nPass --kineo-repo <kineo-BK "
                         "folder> to compute them, or make them on another machine (docs/kineo_baseline.md).")


def method_cfg(base, pred_dir, u, master_pkl, slave_pkl, sa):
    """fusion.kineo for one unit: its pair file and which tracks are the person in each camera.
    sa: track_association.SlaveAssignment (the person's Master tracks and the Slave tracks matched to them)."""
    settings = settings_of(base)
    path = pair_npz(pred_dir, u["sequence"], u["A"]["id"], u["B"]["id"], settings)
    # Longest Master track first: it wins where two tracks of a person overlap, as in compat._merge_person_tracks.
    frames_m, frames_s = tracks_of(master_pkl), tracks_of(slave_pkl)
    matched = [m for m in sa.master_tracks if m not in sa.unmatched]
    pairs = sorted(zip(matched, sa.slave_tracks), key=lambda p: -len(frames_m[p[0]]))
    return {**settings, "revision": npz_meta(path).get("kineo_commit", "by hand") if path.is_file() else None,
            "pred_path": str(path), "expect_master": u["A"]["id"], "expect_slave": u["B"]["id"],
            "expect_tracks": [{"master": m, "slave": s,
                               "frames": np.intersect1d(frames_m[m], frames_s[s]).tolist()} for m, s in pairs]}
