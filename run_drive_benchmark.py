"""Run Harmony4D brute-force configs whose inputs are Google Drive file IDs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

import numpy as np
import yaml

from brute_force_runner import run_brute_force
from config_loader import load_config
from fusion_pipeline.aotr_benchmark import evaluation_protocol, report_csv_name
from preprocessing_data.label_persons import run as label_persons


ROOT = Path(__file__).resolve().parent
DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{25,}")


def is_drive_segment(segment):
    # video is optional: absent/commented -> not downloaded (only the frame size is ever used)
    return DRIVE_ID.fullmatch(segment["ground_truth_dir"]) and all(
        DRIVE_ID.fullmatch(str(camera.get("pkl", ""))) and (not camera.get("video") or DRIVE_ID.fullmatch(str(camera["video"])))
        for camera in segment["cameras"]
    )


def download(file_id, path):
    import gdown
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        return
    from preprocessing_data.gdrive_folder import oauth_download
    if oauth_download(file_id, dst_path=path) is not None:
        print(f"[Drive] {path.name} downloaded ({path.stat().st_size:,} bytes, oauth)", flush=True)
        return
    params = {"id": file_id, "export": "download", "confirm": "t"}
    for url in ("https://drive.usercontent.google.com/download", "https://drive.google.com/uc"):
        with requests.get(url, params=params, headers={"Accept-Encoding": "identity"},
                          stream=True, timeout=(15, 60)) as response:
            if response.status_code != 200 or "attachment" not in response.headers.get("Content-Disposition", "").lower():
                continue
            partial = path.with_suffix(path.suffix + ".http-part")
            with partial.open("wb") as target:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    target.write(chunk)
            size = partial.stat().st_size
            content_length = response.headers.get("Content-Length")
            if content_length and size != int(content_length):
                raise RuntimeError(f"Incomplete download for {path.name}: {size}/{content_length} bytes")
            if size:
                partial.replace(path)
                break
    if not path.is_file():
        gdown.download(id=file_id, output=str(path), use_cookies=False, quiet=True, resume=True)
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError(f"Cannot download {file_id} to {path.name}")
    print(f"[Drive] {path.name} downloaded ({path.stat().st_size:,} bytes)", flush=True)


def extract_poses(archive_path, poses_dir):
    poses_dir.mkdir(parents=True, exist_ok=True)
    persons = set()
    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            name = Path(member.filename).name
            if not re.fullmatch(r"\d+\.npy", name):
                continue
            target = poses_dir / name
            with archive.open(member) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            persons.update(str(person).lower() for person in np.load(target, allow_pickle=True).item())
    return sorted(persons)


def _download_gt_archive(gt_id, archive):
    # ponytail: support zip file IDs (WHAM) AND >50-file poses3d/*.npy Drive folders via gdrive_folder
    if archive.is_file() and archive.stat().st_size:
        return
    try:
        download(gt_id, archive)
        return
    except Exception:
        pass
    from preprocessing_data import gdrive_folder
    entries = gdrive_folder.list_folder(gt_id)
    if not entries:
        raise RuntimeError(f"Cannot download GT archive or public folder {gt_id}")
    zip_id = next((fid for fid, name, is_dir in entries if not is_dir and name.lower() == "poses3d.zip"), None)
    if zip_id:
        download(zip_id, archive)
        return
    tmp_dir = archive.parent / "_gt_folder_tmp"
    gdrive_folder.fetch_gt_folder(entries, tmp_dir)
    npys = sorted(tmp_dir.glob("*.npy"))
    if not npys:
        raise RuntimeError(f"GT folder {gt_id} has no *.npy frames")
    tmp_zip = archive.with_suffix(".zip.part")
    with ZipFile(tmp_zip, "w") as zf:
        for p in npys:
            zf.write(p, f"poses3d/{p.name}")
    tmp_zip.replace(archive)
    shutil.rmtree(tmp_dir, ignore_errors=True)


def prepare_segment_inputs(segment, dataset_dir, *, local_only=False):
    name = segment["name"].removesuffix(f"_{segment['target_person']}")
    archive = dataset_dir / "poses3d.zip"
    cameras = []
    downloads = []
    for camera in segment["cameras"]:
        cam_dir = dataset_dir / "exo" / camera["id"]
        stem = f"harmony4D_{name}_{camera['id']}"
        pkl = cam_dir / f"{stem}_wham" / f"wham_{stem}_ffmpeg.pkl"
        video = cam_dir / "images" / f"{stem}_ffmpeg.mp4"
        downloads.append((camera["pkl"], pkl))
        if camera.get("tracking_result") and DRIVE_ID.fullmatch(str(camera["tracking_result"])):
            downloads.append((camera["tracking_result"], pkl.parent / "tracking_results.pth"))
        kp2d = camera.get("keypoints_2d")
        if isinstance(kp2d, dict):
            for pid, fid in sorted(kp2d.items()):
                if DRIVE_ID.fullmatch(str(fid)):
                    downloads.append((str(fid), pkl.parent / f"keypoints_2d_{pid}.npz"))
        elif isinstance(kp2d, list):
            for idx, fid in enumerate(kp2d):
                if DRIVE_ID.fullmatch(str(fid)):
                    downloads.append((str(fid), pkl.parent / f"keypoints_2d_p{idx}.npz"))
        if camera.get("video"):
            downloads.append((camera["video"], video))
        cameras.append({"id": camera["id"], "pkl": str(pkl), "video": str(video) if camera.get("video") else None})

    if local_only:
        required = [archive, *(path for _, path in downloads)]
        missing = [path.name for path in required if not path.is_file() or not path.stat().st_size]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} of {len(required)} local inputs: {', '.join(missing)}")
    else:
        _download_gt_archive(segment["ground_truth_dir"], archive)
        if segment.get("colmap_dir") and DRIVE_ID.fullmatch(str(segment["colmap_dir"])):
            try:
                from preprocessing_data import gdrive_folder
                gdrive_folder.fetch_colmap(str(segment["colmap_dir"]), dataset_dir)
            except Exception as exc:
                print(f"[Drive] COLMAP skip ({name}): {exc}", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(download, file_id, path) for file_id, path in downloads]
            for future in futures:
                future.result()
    return cameras


def stage_segment(segment, dataset_dir, *, local_only=False):
    cameras = prepare_segment_inputs(segment, dataset_dir, local_only=local_only)
    poses_dir = dataset_dir / "processed_data" / "poses3d"
    persons = extract_poses(dataset_dir / "poses3d.zip", poses_dir)
    if segment["target_person"] not in persons:
        raise ValueError(f"Ground truth for {segment['name']} has no {segment['target_person']}")
    # The Drive configs have no track mapping. Use GT only to assign track IDs.
    label_persons(dataset_dir, persons=persons)
    return {**segment, "ground_truth_dir": str(poses_dir), "cameras": cameras, "_persons": persons}


def segment_protocol(config, segment):
    person = segment.get("target_person")
    if not person:
        return evaluation_protocol(config)
    return evaluation_protocol({**config, "inputs": {**config.get("inputs", {}), "target_person": person}})


def _sequence_name(segment_name):
    return re.sub(r"_aria\d+$", "", segment_name)


def _expand_person_segments(seq_name, seq_segments, persons):
    base = seq_segments[0]
    by_person = {s.get("target_person"): s for s in seq_segments}
    expanded = list(seq_segments)
    for person in persons:
        if person not in by_person:
            expanded.append({**base, "name": f"{seq_name}_{person}", "target_person": person})
    return expanded


def _cached_persons(dataset_dir, seq_segments, report_dir=None):
    for base in (dataset_dir, report_dir):
        if base is None:
            continue
        report = Path(base) / "person_labels_report.json"
        if report.is_file():
            try:
                persons = json.loads(report.read_text(encoding="utf-8")).get("persons") or []
                if persons:
                    return persons
            except Exception:
                pass
    return [s["target_person"] for s in seq_segments if s.get("target_person")]


def report_complete(report, segment, protocol):
    if not report.is_file():
        return False
    pairs, has_end = set(), False
    with report.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row.get("Protocol") == "End" or row.get("Segment") == "End":
                has_end = True
            elif row.get("Segment") == segment["name"] and row.get("Protocol") == protocol:
                pairs.add((row["Cam Master"], row["Cam Slave"]))
    if has_end and pairs:
        # ponytail: End sentinel written by brute_force_runner marks completion even when some cams lacked the person
        return True
    cameras = [camera["id"] for camera in segment["cameras"]]
    return all((master, slave) in pairs for master in cameras for slave in cameras if master != slave)


def run_segments(base_config, segments, report_dir, *, workers=6):
    config = {**base_config, "paths": {
        key: str(report_dir / "work" / key) if key.endswith("_output_dir") else value
        for key, value in base_config["paths"].items()
    }}
    return run_brute_force(
        config, {"segments": segments}, local_report_dir=report_dir, workers=workers
    )


def run_segment(base_config, segment, report_dir, *, workers=6):
    return run_segments(base_config, [segment], report_dir, workers=workers)[segment["name"]]


_DRIVE_URL_ID = re.compile(r"(?:/d/|/folders/|[?&]id=)([A-Za-z0-9_-]{20,})")


def _extract_id(val):
    s = str(val or "").strip()
    m = _DRIVE_URL_ID.search(s)
    return m.group(1) if m else (s if DRIVE_ID.fullmatch(s) else "")


def load_configs_from_sheet(sheet_ref, tab="GVHMR_Test", only=None):
    """Build configs/<tab>/<seq>.yml from a local CSV export or public Google Sheet ID/URL."""
    import io
    path = Path(sheet_ref)
    if path.is_file():
        text = path.read_text(encoding="utf-8-sig")
    else:
        import requests
        sid = _extract_id(sheet_ref)
        if not sid:
            raise FileNotFoundError(f"Sheet CSV not found and not a Drive/Sheet ID: {sheet_ref}")
        r = requests.get(
            f"https://docs.google.com/spreadsheets/d/{sid}/gviz/tq",
            params={"tqx": "out:csv", "sheet": tab},
            timeout=(15, 60),
        )
        r.raise_for_status()
        if r.text.lstrip().startswith("<"):
            raise RuntimeError(f"Sheet {sid} is not public; export tab '{tab}' to CSV and pass --sheet <file.csv>")
        text = r.text
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2:
        raise ValueError(f"Empty sheet/CSV: {sheet_ref}")
    headers = [h.strip().lower() for h in rows[0]]
    wanted = {Path(str(x)).stem.lower() for x in (only or ())}
    col = lambda rl, *ks: next((rl[k] for k in ks if rl.get(k)), "")
    by_seq = {}
    for raw in rows[1:]:
        if not any(c.strip() for c in raw):
            continue
        rl = dict(zip(headers, [c.strip() for c in raw] + [""] * max(0, len(headers) - len(raw))))
        status = col(rl, "status").upper()
        if status and status not in ("SUCCESS", "OK", "DONE", "READY"):
            continue
        seq = re.sub(r"_cam\d+$", "", col(rl, "action", "sequence", "seq", "segment")).strip().lower()
        cam = col(rl, "cam", "camera", "cam_id").strip().lower()
        cam = f"cam{int(cam):02d}" if cam.isdigit() else cam
        # ponytail: keep only exocentric camXX rows (skip egocentric aria01/aria02 glasses rows)
        if not re.fullmatch(r"cam\d+", cam):
            continue
        pkl_id = _extract_id(col(rl, "file pkl", "pkl", "gvhmr_pkl", "file_pkl", "pkl_id"))
        gt_id = _extract_id(col(rl, "gt", "ground_truth", "ground_truth_dir", "poses3d"))
        if not (seq and cam and pkl_id and gt_id) or (wanted and seq not in wanted):
            continue
        rank = (1 if "second_upload" in col(rl, "source_path") else 0, col(rl, "finished_at", "updated_at"))
        prev = by_seq.setdefault(seq, {}).get(cam)
        if prev is not None and prev["_rank"] >= rank:
            continue
        pids = [p.strip() for p in col(rl, "person_ids", "persons", "person_id").split(",") if p.strip()]
        kp_urls = [u.strip() for u in re.split(r"[\r\n,]+", col(rl, "keypoints_2d", "kp2d", "keypoints2d")) if u.strip()]
        kp2d = {pids[i] if i < len(pids) else f"p{i}": fid for i, u in enumerate(kp_urls) if (fid := _extract_id(u))}
        trk_id = _extract_id(col(rl, "tracking_result", "tracking", "tracking_results"))
        by_seq[seq][cam] = {
            "_rank": rank, "gt_id": gt_id, "colmap_id": _extract_id(col(rl, "colmap", "colmap_dir")),
            "cam": {"id": cam, "pkl": pkl_id, **({"tracking_result": trk_id} if trk_id else {}), **({"keypoints_2d": kp2d} if kp2d else {})},
        }
    slug = re.sub(r"[^a-z0-9]+", "_", tab.lower()).strip("_") or "sheet"
    out_dir = ROOT / "configs" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for seq in sorted(by_seq):
        entries = [by_seq[seq][k] for k in sorted(by_seq[seq])]
        if len(entries) < 2:
            continue
        seg = {"name": f"{seq}_aria01", "target_person": "aria01", "ground_truth_dir": entries[-1]["gt_id"], "cameras": [e["cam"] for e in entries]}
        if entries[-1]["colmap_id"]:
            seg["colmap_dir"] = entries[-1]["colmap_id"]
        p = out_dir / f"{seq}.yml"
        p.write_text(yaml.safe_dump({"segments": [seg]}, sort_keys=False), encoding="utf-8")
        written.append(p)
    print(f"[Sheet] Wrote {len(written)} configs to {out_dir}: {[p.stem for p in written]}", flush=True)
    return written


def _write_compare_csv(report_dir, method_csvs):
    """Write side-by-side compare CSV for primary method (first) vs baseline & all other methods."""
    loaded = {}
    for name, path in method_csvs:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as f:
            loaded[name] = {
                (r.get("Segment"), r.get("Target Person"), r.get("Cam Master"), r.get("Cam Slave")): r
                for r in csv.DictReader(f) if r.get("Protocol") != "End" and r.get("Cam Master")
            }
    names = [n for n, _ in method_csvs if n in loaded]
    if len(names) < 2:
        return None
    primary, others = names[0], names[1:]
    keys = sorted(set().union(*(loaded[n] for n in names)))
    if not keys:
        return None
    def _f(v):
        try:
            x = float(str(v).strip())
            return x if x == x and abs(x) < 1e12 else None
        except (ValueError, TypeError):
            return None
    pct = lambda ref, val: round((ref - val) * 100.0 / ref, 2) if (ref is not None and val is not None and ref != 0) else "N/A"
    metrics = [("PA", "pa-mpjpe.all_baseline", "pa-mpjpe.all_method"), ("MP", "mpjpe.all_baseline", "mpjpe.all_method"),
               ("Acc", "accel.baseline", "accel.method"), ("MBLE", "mble.baseline", "mble.method")]
    header = ["Segment", "Target Person", "Cam Master", "Cam Slave", "Frames"]
    for t, _, _ in metrics:
        header += [f"{t}_baseline", *(f"{t}_{n}" for n in others), f"{t}_{primary}", f"%d{t}_vs_base", *(f"%d{t}_vs_{n}" for n in others)]
    rows, acc = [header], [[] for _ in range(len(header) - 5)]
    for k in keys:
        recs = {n: loaded[n].get(k, {}) for n in names}
        frames = next((recs[n].get("Evaluated Frames") for n in names if recs[n].get("Evaluated Frames")), "")
        row, ci = [*k, frames], 0
        for _, bc, mc in metrics:
            vb = next((_f(recs[n].get(bc)) for n in names if _f(recs[n].get(bc)) is not None), None)
            vm = _f(recs[primary].get(mc))
            v_others = [_f(recs[n].get(mc)) for n in others]
            vals = [
                round(vb, 2) if vb is not None else "N/A",
                *(round(v, 2) if v is not None else "N/A" for v in v_others),
                round(vm, 2) if vm is not None else "N/A",
                pct(vb, vm),
                *(pct(v, vm) for v in v_others),
            ]
            for v in vals:
                if isinstance(v, (int, float)):
                    acc[ci].append(v)
                ci += 1
            row.extend(vals)
        rows.append(row)
    rows.append(["AVERAGE", "", f"{len(keys)} pairs", "", ""] + [round(sum(xs) / len(xs), 2) if xs else "N/A" for xs in acc])
    out = report_dir / f"compare_{primary}_vs_{'_'.join(others)}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)
    return out


def _auto_workers(reserve_cores=1, gb_per_worker=1.5):
    # ponytail: reuse RunPod cgroup/cpuset-aware limits; leave 1 core for parent CSV writer
    from run_gvhmr_pipeline import cpu_limit, mem_limit_gb
    cpus = max(1, cpu_limit() - max(0, reserve_cores))
    return max(1, min(cpus, int(mem_limit_gb() * 0.8 / gb_per_worker)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="*", type=Path, help="Default: all Drive brute-force configs in configs/ (or sequence names when --sheet is set)")
    parser.add_argument("--sheet", type=str, default=None, help="Local CSV export or public Google Sheet URL/ID (generates configs/<tab>/*.yml)")
    parser.add_argument("--tab", type=str, default="GVHMR_Test", help="Google Sheet tab name when --sheet is a Sheet URL/ID (default: GVHMR_Test)")
    parser.add_argument("--methods", nargs="+", default=None, help="Fusion methods to run per sequence on the same cached inputs (e.g. --methods convex_l2 naive)")
    parser.add_argument("--workers", type=int, default=6, help="Parallel pair workers (default: 6; 0 = max pod/host cores minus 1 for CSV writer)")
    parser.add_argument("--reverse", action="store_true", help="Run configs and cameras from bottom to top")
    parser.add_argument("--cleanup", action="store_true", help="Delete input cache and worker temp dirs after each completed sequence (keeps CSV + person_labels_report.json for resume)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--download-only", action="store_true", help="Cache inputs without launching the benchmark")
    modes.add_argument("--local-only", action="store_true", help="Evaluate using cached inputs only")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be >= 0")
    if args.workers == 0:
        args.workers = _auto_workers()
        print(f"[Drive] Auto workers={args.workers} (reserved 1 core for CSV writer)", flush=True)
    cfg_paths = load_configs_from_sheet(args.sheet, tab=args.tab, only=args.configs) if args.sheet else (args.configs or sorted((ROOT / "configs").glob("*.yml")))
    segments = [segment for path in cfg_paths
                for segment in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("segments", [])
                if is_drive_segment(segment)]
    if args.reverse:
        segments = [{**s, "cameras": list(reversed(s["cameras"]))} for s in reversed(segments)]
    if not segments:
        parser.error("No segments with Drive file IDs found")

    for segment in segments:
        name = segment["name"]
        if not re.fullmatch(r"\d{3}_[a-z0-9]+_aria\d+", name) or any(
            not re.fullmatch(r"cam\d+", camera["id"]) for camera in segment["cameras"]
        ):
            raise ValueError(f"Invalid Harmony4D segment or camera name in {name!r}")

    grouped = {}
    for segment in segments:
        grouped.setdefault(_sequence_name(segment["name"]), []).append(segment)

    if not args.download_only:
        config = load_config(ROOT / "configs" / "pipeline.yml")
        # These per-pair overrides were selected on Hugging.
        config["fusion"].setdefault("master_protection", {})["pair_modes"] = {}
        methods = [m.strip().lower() for m in args.methods] if args.methods else [str(config["fusion"].get("method", "aotr")).strip().lower()]
        method_configs = [(m, {**config, "fusion": {**config["fusion"], "method": m}}) for m in methods]
    reports = ROOT / "output" / "drive_benchmark"
    datasets = ROOT / "input" / "drive_benchmark"
    downloaded = 0
    final_checks = []
    for seq_name, seq_segments in grouped.items():
        primary = seq_segments[0]
        dataset_dir = datasets / seq_name
        if not dataset_dir.exists() and (datasets / f"{seq_name}_aria01").exists():
            dataset_dir = datasets / f"{seq_name}_aria01"
        report_dir = reports / seq_name
        if not report_dir.exists() and (reports / f"{seq_name}_aria01").exists():
            report_dir = reports / f"{seq_name}_aria01"
        if not args.download_only:
            known_persons = _cached_persons(dataset_dir, seq_segments, report_dir=report_dir)
            known_segments = _expand_person_segments(seq_name, seq_segments, known_persons)
            has_labels = (dataset_dir / "person_labels_report.json").is_file() or (report_dir / "person_labels_report.json").is_file()
            if has_labels and all(
                report_complete(report_dir / report_csv_name(m_cfg), seg, segment_protocol(m_cfg, seg))
                for _, m_cfg in method_configs for seg in known_segments
            ):
                print(f"[Drive] {seq_name} ({', '.join(known_persons)}, {','.join(methods)}): already complete", flush=True)
                final_checks.extend((report_dir, m_cfg, seg) for _, m_cfg in method_configs for seg in known_segments)
                continue
        print(f"[Drive] Starting {seq_name} | cache={dataset_dir}", flush=True)
        try:
            if args.download_only:
                cameras = prepare_segment_inputs(primary, dataset_dir)
                downloaded += 1
                print(f"[Drive] {seq_name}: {1 + 2 * len(cameras)} input files ready", flush=True)
                continue
            staged = stage_segment(primary, dataset_dir, local_only=args.local_only)
            persons = staged.pop("_persons", None) or [s.get("target_person") for s in seq_segments]
            local_segments = _expand_person_segments(
                seq_name,
                [{**staged, "name": s["name"], "target_person": s["target_person"]} for s in seq_segments],
                persons,
            )
            report_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dataset_dir / "person_labels_report.json", report_dir)
            cameras = len(primary["cameras"])
            for method_name, m_cfg in method_configs:
                if all(report_complete(report_dir / report_csv_name(m_cfg), seg, segment_protocol(m_cfg, seg)) for seg in local_segments):
                    print(f"[Drive] {seq_name} [{method_name}]: already complete", flush=True)
                else:
                    results = run_segments(m_cfg, local_segments, report_dir, workers=args.workers)
                    for seg in local_segments:
                        print(f"[Drive] {seg['name']} [{method_name}]: {len(results.get(seg['name'], []))}/{cameras * (cameras - 1)} pairs reported", flush=True)
                final_checks.extend((report_dir, m_cfg, seg) for seg in local_segments)
            if len(method_configs) >= 2:
                comp = _write_compare_csv(report_dir, [(m, report_dir / report_csv_name(mc)) for m, mc in method_configs])
                if comp is not None:
                    print(f"[Drive] {seq_name}: wrote {comp.name}", flush=True)
            if args.cleanup and all(
                report_complete(report_dir / report_csv_name(m_cfg), seg, segment_protocol(m_cfg, seg))
                for _, m_cfg in method_configs for seg in local_segments
            ):
                # ponytail: free disk only after ALL requested methods complete; CSV + person_labels_report.json stay for resume
                shutil.rmtree(report_dir / "brute_force_workers", ignore_errors=True)
                if scratch := os.environ.get("BRUTE_WORKERS_DIR"):
                    shutil.rmtree(Path(scratch) / report_dir.name, ignore_errors=True)
                shutil.rmtree(dataset_dir, ignore_errors=True)
                print(f"[Drive] {seq_name}: cleaned input cache & worker temp", flush=True)
        except Exception as exc:
            print(f"[Drive] {seq_name}: {exc}", flush=True)
            final_checks.extend((report_dir, m_cfg, seg) for _, m_cfg in method_configs for seg in seq_segments)
    if args.download_only:
        print(f"[Drive] Inputs ready for {downloaded}/{len(grouped)} datasets", flush=True)
        return int(downloaded != len(grouped))
    return 0 if all(report_complete(rdir / report_csv_name(m_cfg), seg, segment_protocol(m_cfg, seg))
                    for rdir, m_cfg, seg in final_checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
