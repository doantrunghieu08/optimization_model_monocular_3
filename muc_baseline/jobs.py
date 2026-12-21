"""MUC stage, part 1 (venv311): everything MUC needs for one sequence YAML -> <pred-dir>/<seq>/job.json.

Units are exactly run_method_comparison.build_units(YAML) (segment target_person, every ordered camera
pair), so the MUC files cover the same pairs the evaluator will score. Per (person, camera) view:
  frame_ids   GVHMR payload frame ids (the pose export keys its frames by them);
  boxes       MUC crop boxes from GVHMR's 2D keypoints (MUC get_bbox x1.2, process_bbox), in pixels of
              image_size; frames without enough confident joints are interpolated from neighbours;
  K           the same intrinsics the fusion uses (preprocess_pipeline.calib.resolve_intrinsics: size-based
              estimate f = hypot(W, H) unless the project put a calib.txt there). Only used to place MUC's
              body in the camera frame; MUC itself never sees K;
  video       YAML video_local / video, else the --videos table (e.g. configs/harmony4D-train.xlsx, column
              original_video), else a file under --video-dir; Drive IDs are downloaded into
              <data-dir>/<seq>/exo/<cam>/images/.
Views whose npz already matches the job (fingerprint) are not recomputed and need no video.
association.method (configs/pipeline.yml): under track_assoc the Slave view of a pair is the track that track-assoc
matched to the Master's track, as in run_method_comparison.py (track_association.assign_slave); the Slave's
*_person_mapping.txt does not choose it. When these are exactly the tracks of some person's own view, that view is
reused; otherwise a view 'track_<ids>' is added. Pair files and job.json then go to <pred-dir>/<seq>/track_assoc/.

  venv311/bin/python -m muc_baseline.jobs configs/013_grappling2.yml --pred-dir output_muc/predictions \\
      --videos configs/harmony4D-train.xlsx [--video-dir /workspace/videos] [--no-download]
Exit code: 0 ready (or already done), 2 missing videos / bad input, 3 download failed (retry later).
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muc_baseline.shared import (PAIR_REVISION, VIEW_REVISION, camera_id, drive_folder_id, drive_id,  # noqa: E402
                                 fingerprint, job_json,
                                 muc_crop_boxes, npz_meta, pair_npz, read_video_table, track_view_name,
                                 view_npz)

PIPELINE_CONFIG = "configs/pipeline.yml"   # paths.j_regressor_3d / paths.keypoints3d_map: same joints as run_pose_export
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")


class JobError(Exception):
    """Input problem that retrying will not fix (missing video entry, no keypoints...)."""


class DownloadError(Exception):
    """Download failed: retry later."""


def regressor_spec():
    """Rows of the evaluator's joint regressor (the same 21 joints run_pose_export exports)."""
    import yaml
    paths = yaml.safe_load((ROOT / PIPELINE_CONFIG).read_text(encoding="utf-8"))["paths"]
    m = yaml.safe_load((ROOT / paths["keypoints3d_map"]).read_text(encoding="utf-8"))
    from pose_pipeline.smpl_runner import FACE_VERTEX_IDS
    return {"path": str(ROOT / paths["j_regressor_3d"]),
            "names": [k["name"] for k in m["keypoints"]],
            "indices": [int(k["regressor_index"]) for k in m["keypoints"]],
            "face_vertex_ids": dict(FACE_VERTEX_IDS)}


def _payload(pkl, person, cache):
    from compat import load_joblib_compat, resolve_person_payload
    key = str(pkl)
    if key not in cache:
        cache[key] = load_joblib_compat(pkl)
    return resolve_person_payload(cache[key], pkl_path=Path(pkl), target_person=person)


def gvhmr_video_name(pkl, cache):
    """File name of the video GVHMR ran on (people.<p>.source_path of a gvhmr-harmony4d pkl), or None."""
    from compat import load_joblib_compat
    key = str(pkl)
    if key not in cache:
        cache[key] = load_joblib_compat(pkl)
    raw = cache[key]   # compat unwraps the bundle to {p0: {...}, p1: {...}}; a raw pkl keeps it under "people"
    people = (raw.get("people") or raw) if isinstance(raw, dict) else {}
    for p in people.values():
        src = p.get("source_path") if isinstance(p, dict) else None
        if src:
            return Path(str(src)).name
    return None


def view_inputs(entry, person, cache):
    """(spec without video, reason) for one camera entry of the YAML; spec None when the person has no
    usable track there (reason says why)."""
    from preprocess_pipeline.calib import resolve_intrinsics
    from run_method_comparison import _local_or, _local_video
    pkl = _local_or(entry, "pkl")
    if not (pkl and Path(str(pkl)).is_file()):
        raise JobError(f"{entry['id']}: pkl is not on this machine (run label_persons first)")
    payload = _payload(pkl, person, cache)
    if not payload or payload.get("pose") is None:
        return None, f"no {person} track in {entry['id']}"
    frame_ids = np.asarray(payload["frame_ids"], int).reshape(-1)
    tr = payload.get("tracking_results_for_reproj") or {}
    kp = np.asarray(tr.get("keypoints")) if tr.get("keypoints") is not None else None
    if kp is None or kp.ndim != 3 or kp.shape[-1] < 3:
        return None, f"no 2D keypoints for {person} in {entry['id']}"
    kp_ids = np.asarray(tr.get("frame_id", np.arange(len(kp))), int).reshape(-1)
    rows = {int(f): i for i, f in enumerate(kp_ids)}
    aligned = np.zeros((len(frame_ids), kp.shape[1], 3))
    for t, f in enumerate(frame_ids):   # frames without 2D keypoints get conf 0 -> interpolated box
        if int(f) in rows:
            aligned[t] = kp[rows[int(f)], :, :3]
    K, k_source = resolve_intrinsics(_local_video(entry), pkl, entry.get("image_size"))
    K = np.asarray(K, float)
    image_size = [float(v) for v in (entry.get("image_size") or (2 * K[0, 2], 2 * K[1, 2]))]
    try:
        boxes, own = muc_crop_boxes(aligned, image_size)
    except ValueError as ex:
        return None, f"{person} in {entry['id']}: {ex}"
    return {"camera": entry["id"], "person": person, "pkl": str(pkl), "gvhmr_video": gvhmr_video_name(pkl, cache),
            "frame_ids": frame_ids.tolist(),
            "boxes": np.round(boxes, 3).tolist(), "own_box_frames": int(own.sum()),
            "K": K.tolist(), "K_source": k_source, "image_size": image_size}, None


def find_video(entry, sequence, table, video_dirs):
    """(local path or None, Drive ID or None, where it came from)."""
    from run_method_comparison import _local_video
    local = _local_video(entry)
    if local:
        return local, None, "YAML"
    did = drive_id(entry.get("video"))
    if did:
        return None, did, "YAML video"
    cam = camera_id(entry["id"])
    value = (table or {}).get((sequence.lower(), cam))
    if value:
        p = Path(os.path.expanduser(value))
        if p.is_file():
            return str(p), None, "table"
        if drive_id(value):
            return None, drive_id(value), "table"
    for d in video_dirs or []:
        num = cam[3:]
        pats = [f"**/*{sequence}*cam{num}*", f"**/{sequence}/**/cam{num}/**/*", f"**/*{sequence}*{int(num)}*"]
        for pat in pats:
            hits = sorted(h for h in glob.glob(str(Path(d) / pat), recursive=True)
                          if h.lower().endswith(VIDEO_EXT) and Path(h).is_file())
            if hits:
                return hits[0], None, f"--video-dir {d}"
    if drive_folder_id(value):   # a folder link cannot be downloaded as one video: say so instead of "no row"
        return None, None, "folder"
    return None, None, None


def download_video(file_id, dest_dir, what):
    """gdown into dest_dir (same helper as label_persons); reuse a finished earlier download."""
    marker = Path(dest_dir) / f".muc_video_{file_id}.txt"
    if marker.is_file():
        p = Path(marker.read_text(encoding="utf-8").strip())
        if p.is_file() and p.stat().st_size > 0:
            return p
    from preprocessing_data.label_persons import download_drive_file
    try:
        path = download_drive_file(file_id, dest_dir, what)
    except Exception as ex:   # quota, permission, network: retry later
        raise DownloadError(f"{what}: {type(ex).__name__}: {ex}") from ex
    marker.write_text(str(path), encoding="utf-8")
    return path


def association_settings():
    """association.* of configs/pipeline.yml, the file run_method_comparison.py scores with."""
    import yaml
    from track_association import association_cfg
    return association_cfg(yaml.safe_load((ROOT / PIPELINE_CONFIG).read_text(encoding="utf-8")))


def track_set(entry, person, cache):
    """Sorted tracks of `person` in the camera's pkl, under the mapping in force (compat.person_mapping_override)."""
    from compat import resolve_target_track_ids
    from run_method_comparison import _local_or
    pkl = _local_or(entry, "pkl")   # view_inputs has loaded it
    return tuple(sorted(str(t) for t in resolve_target_track_ids(cache[str(pkl)], pkl_path=Path(pkl),
                                                                 target_person=person)))


def slave_view(u, store_dir, cache, assoc_cache, view_tracks, add_view):
    """association.method=track_assoc: (view key of the unit's Slave, its tracks joined by '+'), with the tracks
    chosen by the same call as run_method_comparison.py. A person's own view is reused when it has these tracks."""
    from compat import person_mapping_override
    from run_method_comparison import _local_or
    from track_association import assign_slave
    pkls = {}
    for side in ("A", "B"):
        pkls[side] = _local_or(u[side], "pkl")
        if not (pkls[side] and Path(str(pkls[side])).is_file()):
            raise JobError(f"{u[side]['id']}: pkl is not on this machine (run label_persons first)")
    try:
        sa = assign_slave(pkls["A"], u["A"]["id"], pkls["B"], u["B"]["id"], u["person"], store_dir, cache=assoc_cache)
    except ImportError as ex:
        raise JobError(f"association.method=track_assoc needs the track-assoc package ({ex}): "
                       "pip install -r requirements.txt") from ex
    except Exception as ex:   # StaleAssociationError etc.: the scoring step would stop on it too
        raise JobError(f"track_assoc {u['A']['id']} -> {u['B']['id']}: {type(ex).__name__}: {ex}") from ex
    tracks = tuple(sorted(sa.slave_tracks))
    cam = u["B"]["id"]
    key = view_tracks.get((cam, tracks), (track_view_name(tracks), cam))
    with person_mapping_override({pkls["B"]: sa.mapping}):
        add_view(u["B"], key, u["person"])
    return key, "+".join(tracks)


def build_job(config, pred_dir, data_dir="inputs/drive_gvhmr", videos=None, video_dirs=(), ckpt="rich",
              only=None, download=True, log=print):
    """Write job.json for one YAML. Returns (status, message, job_path):
    'done'  every pair file is already there for these inputs;
    'ready' job.json written, run muc_baseline/infer.py on it;
    raises JobError (missing video / bad input) or DownloadError (retry later)."""
    import yaml
    from run_method_comparison import build_units
    assoc = association_settings()
    brute = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    units = build_units(brute)
    if only:   # (person, master, slave), e.g. the smoke pair
        units = [u for u in units if (u["person"], u["A"]["id"], u["B"]["id"]) == tuple(only)]
    if not units:
        raise JobError(f"{config}: no units" + (f" for {only}" if only else ""))
    sequences = sorted({u["sequence"] for u in units})
    if len(sequences) != 1:
        raise JobError(f"{config}: one sequence per job, got {sequences}")
    seq = sequences[0]
    conflicts = []
    table = read_video_table(videos, conflicts=conflicts) if videos else None
    reg = regressor_spec()
    import hashlib   # content, not path: the same files on the Mac and on the pod give the same fingerprint
    reg_id = {k: reg[k] for k in ("names", "indices", "face_vertex_ids")}
    reg_id["sha1"] = hashlib.sha1(Path(reg["path"]).read_bytes()).hexdigest()[:16]
    cache, views, skipped_views, view_tracks = {}, {}, {}, {}

    def add_view(entry, key, person):
        """Compute the inputs of view `key` once; the person's tracks come from the mapping in force."""
        if key in views or key in skipped_views:
            return
        spec, why = view_inputs(entry, person, cache)
        if spec is None:
            skipped_views[key] = why
            return
        spec["person"] = key[0]
        spec["fingerprint"] = fingerprint({k: spec[k] for k in ("frame_ids", "boxes", "image_size")}
                                          | {"ckpt": ckpt, "revision": VIEW_REVISION})
        spec["out"] = str(view_npz(pred_dir, seq, *key).resolve())
        spec["entry"] = entry
        views[key] = spec

    for u in units:
        for side in ("A",) if assoc["method"] == "track_assoc" else ("A", "B"):
            key = (u["person"], u[side]["id"])
            add_view(u[side], key, u["person"])
            if key in views:
                view_tracks.setdefault((key[1], track_set(u[side], u["person"], cache)), key)
    pairs, skipped_pairs, assoc_cache = [], [], {}
    for u in units:
        a, b = (u["person"], u["A"]["id"]), (u["person"], u["B"]["id"])
        slave_tracks = None
        if assoc["method"] == "track_assoc" and a in views:
            b, slave_tracks = slave_view(u, assoc["store_dir"], cache, assoc_cache, view_tracks, add_view)
        if a not in views or b not in views:
            skipped_pairs.append({"person": u["person"], "master": u["A"]["id"], "slave": u["B"]["id"],
                                  "reason": skipped_views.get(a) or skipped_views.get(b)})
            continue
        fp = fingerprint({"master": views[a]["fingerprint"], "slave": views[b]["fingerprint"],
                          "K": views[a]["K"], "regressor": reg_id, "revision": PAIR_REVISION}
                         | ({} if slave_tracks is None else {"slave_tracks": slave_tracks}))
        pair = {"person": u["person"], "master": u["A"]["id"], "slave": u["B"]["id"], "fingerprint": fp,
                "out": str(pair_npz(pred_dir, seq, u["person"], u["A"]["id"], u["B"]["id"], assoc["method"]).resolve())}
        if slave_tracks is not None:
            pair.update(slave_view=b[0], slave_tracks=slave_tracks)
        pairs.append(pair)
    if not pairs:
        raise JobError(f"{seq}: no pair has the person in both cameras ({len(skipped_pairs)} skipped)")
    todo_pairs = [p for p in pairs if (npz_meta(p["out"]) or {}).get("fingerprint") != p["fingerprint"]]
    needed = {k for p in todo_pairs for k in ((p["person"], p["master"]), (p.get("slave_view", p["person"]), p["slave"]))}
    todo_views = [k for k in needed if (npz_meta(views[k]["out"]) or {}).get("fingerprint") != views[k]["fingerprint"]]
    jp = job_json(pred_dir, seq, assoc["method"])
    if not todo_pairs:
        return "done", f"{seq}: all {len(pairs)} MUC pair files are up to date", jp

    # videos only for the views that still have to be computed (one video per camera)
    cams = sorted({c for _, c in todo_views})
    entries = {c: views[k]["entry"] for k in views for c in [k[1]]}
    video_of, missing, downloaded = {}, [], []
    for cam in cams:
        path, did, source = find_video(entries[cam], seq, table, video_dirs)
        if path is None and did:
            if not download:
                missing.append(f"{cam} (Drive {did}, --no-download)")
                continue
            dest = Path(data_dir) / seq / "exo" / cam / "images"
            log(f"[muc jobs] download {seq} {cam} video ({source}): Drive {did}")
            path = str(download_video(did, dest, f"{seq} {cam} video"))
            downloaded.append(path)
        if path is None:
            missing.append(f"{cam} (the table links a Drive FOLDER, not a video file)" if source == "folder" else cam)
            continue
        video_of[cam] = {"path": str(Path(path).resolve()), "source": source}
        for a_, c_, kept, other in conflicts:
            if a_ == seq.lower() and c_ == cam and source == "table":
                log(f"[muc jobs] NOTE {seq} {cam}: the table has another video for this camera ({other}); "
                    f"using the first row ({kept})")
        want = {views[k].get("gvhmr_video") for k in todo_views if k[1] == cam} - {None}
        if want and Path(path).name not in want:
            log(f"[muc jobs] WARNING {seq} {cam}: video file {Path(path).name} != the one GVHMR ran on "
                f"({', '.join(sorted(want))}); frame ids only match if it is the same video")
    if missing:
        no_row = [m for m in missing if " " not in m]   # the others already say why (--no-download, folder link)
        hint = ("" if not no_row else f" (the table {videos} has no row for action {seq.lower()} and "
                f"{', '.join(no_row)})" if videos else " (pass --videos <table> or --video-dir, or set video_local in the YAML)")
        raise JobError(f"{seq}: no video for {len(missing)} camera(s): {', '.join(missing)}{hint}")

    job = {"sequence": seq, "config": str(Path(config).resolve()), "ckpt": ckpt,
           "association": assoc["method"], "regressor": reg, "view_revision": VIEW_REVISION, "pair_revision": PAIR_REVISION,
           "views": [], "pairs": todo_pairs, "pairs_total": len(pairs),
           "skipped_pairs": skipped_pairs, "downloaded_videos": downloaded}
    for k in sorted(views):
        v = dict(views[k])
        v.pop("entry")
        v["todo"] = k in todo_views
        if v["todo"]:
            v["video"] = video_of[k[1]]["path"]
            v["video_source"] = video_of[k[1]]["source"]
        job["views"].append(v)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(job, indent=1), encoding="utf-8")
    msg = (f"{seq}: {len(todo_views)} view(s) to compute ({len(cams)} video(s)), {len(todo_pairs)}/{len(pairs)} "
           f"pair file(s) to write; {len(skipped_pairs)} pair(s) skipped (person absent)")
    return "ready", msg, jp


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("config", help="sequence YAML (configs/<seq>.yml)")
    ap.add_argument("--pred-dir", default="output_muc/predictions")
    ap.add_argument("--data-dir", default="inputs/drive_gvhmr", help="where downloaded videos go")
    ap.add_argument("--videos", help="table (.xlsx/.csv/.tsv) with columns action, cam, original_video")
    ap.add_argument("--video-dir", nargs="+", default=[], help="folders searched for <seq>*cam<NN>*.mp4")
    ap.add_argument("--ckpt", default="rich", choices=["rich", "human36m"])
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    try:
        status, msg, jp = build_job(a.config, a.pred_dir, a.data_dir, a.videos, a.video_dir, a.ckpt,
                                    download=not a.no_download)
    except JobError as ex:
        print(f"[muc jobs] ERROR {ex}")
        sys.exit(2)
    except DownloadError as ex:
        print(f"[muc jobs] ERROR download: {ex}")
        sys.exit(3)
    print(f"[muc jobs] {status}: {msg}\n[muc jobs] job: {jp}")


if __name__ == "__main__":
    main()
