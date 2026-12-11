import csv
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from run_drive_benchmark import _download_gt_archive, extract_poses, is_drive_segment, load_configs_from_sheet, main, prepare_segment_inputs, report_complete, run_segment, segment_protocol


class DriveBenchmarkTest(unittest.TestCase):
    def test_keeps_successful_downloads_when_staging_fails(self):
        name = "001_mma5_aria01"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "configs/brute_force_sample.yml").write_text(
                f"segments:\n- name: {name}\n  ground_truth_dir: 1example_drive_id_0123456789\n  cameras: []\n",
                encoding="utf-8",
            )
            dataset_dir = root / "input" / "drive_benchmark" / "001_mma5"

            def fail_after_download(segment, directory, *, local_only):
                self.assertFalse(local_only)
                self.assertEqual(directory, dataset_dir)
                directory.mkdir(parents=True)
                (directory / "poses3d.zip").write_bytes(b"downloaded")
                raise RuntimeError("camera download failed")

            with patch("run_drive_benchmark.ROOT", root), patch("sys.argv", ["run_drive_benchmark.py"]), \
                    patch("run_drive_benchmark.load_config", return_value={"fusion": {}}), \
                    patch("run_drive_benchmark.stage_segment", side_effect=fail_after_download):
                self.assertEqual(main(), 1)
            self.assertEqual((dataset_dir / "poses3d.zip").read_bytes(), b"downloaded")

    def test_local_only_uses_cache_and_reports_missing_inputs(self):
        segment = {
            "name": "001_mma5_aria01", "target_person": "aria01", "ground_truth_dir": "gt-id",
            "cameras": [{"id": "cam01", "pkl": "pkl-id", "video": "video-id"}],
        }
        with TemporaryDirectory() as tmp, patch("run_drive_benchmark.download") as download:
            root = Path(tmp)
            stem = "harmony4D_001_mma5_cam01"
            pkl = root / "exo" / "cam01" / f"{stem}_wham" / f"wham_{stem}_ffmpeg.pkl"
            video = root / "exo" / "cam01" / "images" / f"{stem}_ffmpeg.mp4"
            for path in (root / "poses3d.zip", pkl):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"cached")
            with self.assertRaisesRegex(FileNotFoundError, video.name):
                prepare_segment_inputs(segment, root, local_only=True)
            video.parent.mkdir()
            video.write_bytes(b"cached")
            cameras = prepare_segment_inputs(segment, root, local_only=True)
            self.assertEqual(cameras[0]["pkl"], str(pkl))
            download.assert_not_called()

    def test_extracts_numeric_frames_and_finds_people(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = BytesIO()
            np.save(frame, {"aria01": np.zeros((17, 3)), "aria02": np.zeros((17, 3))})
            with ZipFile(root / "poses3d.zip", "w") as archive:
                archive.writestr("poses3d/00001.npy", frame.getvalue())
                archive.writestr("poses3d/00001(1).npy", b"ignored duplicate")
            poses = root / "ground_truth"
            self.assertEqual(extract_poses(root / "poses3d.zip", poses), ["aria01", "aria02"])
            self.assertEqual([p.name for p in poses.iterdir()], ["00001.npy"])

    def test_completion_requires_both_directions_under_current_protocol(self):
        file_id = "1example_drive_id_0123456789"
        segment = {"name": "test", "ground_truth_dir": file_id, "cameras": [
            {"id": cam_id, "pkl": file_id, "video": file_id} for cam_id in ("cam01", "cam02")
        ]}
        self.assertTrue(is_drive_segment(segment))
        self.assertFalse(is_drive_segment({**segment, "ground_truth_dir": "input/gt"}))
        with TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.csv"
            with report.open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                writer.writerow(["Segment", "Protocol", "Cam Master", "Cam Slave"])
                writer.writerow(["test", "current", "cam01", "cam02"])
                writer.writerow(["test", "stale", "cam02", "cam01"])
            self.assertFalse(report_complete(report, segment, "current"))
            with report.open("a", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(["test", "current", "cam02", "cam01"])
            self.assertTrue(report_complete(report, segment, "current"))
            # Partial camera coverage + End sentinel -> complete for matching protocol only
            seg3 = {**segment, "cameras": [{"id": c, "pkl": file_id} for c in ("cam01", "cam02", "cam03")]}
            self.assertFalse(report_complete(report, seg3, "current"))
            with report.open("a", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(["End", "End", "End", "End"])
            self.assertTrue(report_complete(report, seg3, "current"))
            self.assertFalse(report_complete(report, seg3, "other_proto"))

    def test_run_segment_defaults_to_6_workers(self):
        segment = {"name": "001_mma5_aria01", "cameras": []}
        base_config = {"paths": {"fused_output_dir": "output/fused"}}
        with patch("run_drive_benchmark.run_brute_force", return_value={"001_mma5_aria01": []}) as run_bf:
            run_segment(base_config, segment, Path("output/drive_benchmark/001_mma5_aria01"))
        self.assertEqual(run_bf.call_args.kwargs["workers"], 6)

    def test_expands_both_persons_into_one_parallel_run(self):
        file_id = "1example_drive_id_0123456789"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "configs/002_sword3.yml").write_text(
                "segments:\n"
                "- name: 002_sword3_aria01\n"
                "  target_person: aria01\n"
                f"  ground_truth_dir: {file_id}\n"
                "  cameras:\n"
                f"  - id: cam01\n    pkl: {file_id}\n    video: {file_id}\n"
                f"  - id: cam02\n    pkl: {file_id}\n    video: {file_id}\n",
                encoding="utf-8",
            )
            dataset_dir = root / "input" / "drive_benchmark" / "002_sword3"
            dataset_dir.mkdir(parents=True)
            (dataset_dir / "person_labels_report.json").write_text('{"persons": ["aria01", "aria02"]}', encoding="utf-8")
            base_cfg = {"fusion": {"aotr": {"enabled": True}, "method": "aotr"}, "paths": {"fused_output_dir": "out"}}

            def fake_stage(seg, directory, *, local_only):
                self.assertEqual(directory, dataset_dir)
                return {**seg, "ground_truth_dir": str(directory / "poses3d"), "cameras": seg["cameras"],
                        "_persons": ["aria01", "aria02"]}

            def fake_run_bf(cfg, brute_cfg, *, local_report_dir, workers):
                self.assertEqual(workers, 6)
                names = [s["name"] for s in brute_cfg["segments"]]
                self.assertEqual(names, ["002_sword3_aria01", "002_sword3_aria02"])
                from fusion_pipeline.aotr_benchmark import report_csv_name
                csv_path = Path(local_report_dir) / report_csv_name(cfg)
                with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    w.writerow(["Segment", "Protocol", "Cam Master", "Cam Slave"])
                    for s in brute_cfg["segments"]:
                        proto = segment_protocol(cfg, s)
                        w.writerow([s["name"], proto, "cam01", "cam02"])
                        w.writerow([s["name"], proto, "cam02", "cam01"])
                return {n: [{}, {}] for n in names}

            with patch("run_drive_benchmark.ROOT", root), \
                    patch("sys.argv", ["run_drive_benchmark.py", "--local-only"]), \
                    patch("run_drive_benchmark.load_config", return_value=base_cfg), \
                    patch("run_drive_benchmark.stage_segment", side_effect=fake_stage), \
                    patch("run_drive_benchmark.run_brute_force", side_effect=fake_run_bf):
                self.assertEqual(main(), 0)

    def test_reverse_runs_configs_and_cameras_bottom_to_top(self):
        file_id = "1example_drive_id_0123456789"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            for name in ("001_mma5", "002_sword3"):
                (root / f"configs/{name}.yml").write_text(
                    "segments:\n"
                    f"- name: {name}_aria01\n  target_person: aria01\n  ground_truth_dir: {file_id}\n"
                    f"  cameras:\n  - id: cam01\n    pkl: {file_id}\n    video: {file_id}\n"
                    f"  - id: cam02\n    pkl: {file_id}\n    video: {file_id}\n",
                    encoding="utf-8",
                )
            seen = []

            def fake_stage(seg, directory, *, local_only):
                seen.append((seg["name"], [c["id"] for c in seg["cameras"]]))
                return {**seg, "ground_truth_dir": str(directory / "poses3d"), "cameras": seg["cameras"], "_persons": ["aria01"]}

            with patch("run_drive_benchmark.ROOT", root), \
                    patch("sys.argv", ["run_drive_benchmark.py", "--reverse"]), \
                    patch("run_drive_benchmark.load_config", return_value={"fusion": {}, "paths": {"fused_output_dir": "out"}}), \
                    patch("run_drive_benchmark.stage_segment", side_effect=fake_stage), \
                    patch("run_drive_benchmark.run_brute_force", side_effect=lambda cfg, bc, **kw: {s["name"]: [] for s in bc["segments"]}):
                main()
            self.assertEqual(seen, [("002_sword3_aria01", ["cam02", "cam01"]), ("001_mma5_aria01", ["cam02", "cam01"])])

    def test_load_configs_from_sheet_csv_and_gt_folder_zip(self):
        fid = lambda s: f"1{s}_drive_id_0123456789012345"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "gvhmr_test.csv"
            csv_path.write_text(
                "action,cam,status,file PKL,GT,tracking_result,person_ids,keypoints_2d,colmap\n"
                f"001_Grappling2,cam01,SUCCESS,https://drive.google.com/file/d/{fid('p1')}/view,{fid('gt')},{fid('t1')},\"p0,p1\",\"{fid('k0')}\n{fid('k1')}\",{fid('cm')}\n"
                f"001_Grappling2,2,SUCCESS,{fid('p2')},{fid('gt')},,,,{fid('cm')}\n"
                f"001_Grappling2,aria01,SUCCESS,{fid('ego')},{fid('gt')},,,,{fid('cm')}\n"
                f"002_skip,cam01,FAILED,{fid('p3')},{fid('gt')},,,,\n",
                encoding="utf-8",
            )
            with patch("run_drive_benchmark.ROOT", root):
                paths = load_configs_from_sheet(csv_path, tab="GVHMR_Test")
            self.assertEqual([p.name for p in paths], ["001_grappling2.yml"])
            import yaml
            seg = yaml.safe_load(paths[0].read_text(encoding="utf-8"))["segments"][0]
            self.assertEqual(seg["name"], "001_grappling2_aria01")
            self.assertEqual([c["id"] for c in seg["cameras"]], ["cam01", "cam02"])
            self.assertEqual(seg["cameras"][0]["keypoints_2d"], {"p0": fid("k0"), "p1": fid("k1")})
            self.assertEqual(seg["colmap_dir"], fid("cm"))

            archive = root / "poses3d.zip"
            def fake_fetch(entries, dst):
                dst.mkdir(parents=True, exist_ok=True)
                (dst / "00001.npy").write_bytes(b"npy")
            with patch("run_drive_benchmark.download", side_effect=RuntimeError("not a zip")), \
                    patch("preprocessing_data.gdrive_folder.list_folder", return_value=[(fid("f1"), "00001.npy", False)]), \
                    patch("preprocessing_data.gdrive_folder.fetch_gt_folder", side_effect=fake_fetch):
                _download_gt_archive(fid("gt"), archive)
            with ZipFile(archive) as zf:
                self.assertEqual(zf.namelist(), ["poses3d/00001.npy"])

    def test_cleanup_removes_inputs_and_resume_skips_completed_sequence(self):
        file_id = "1example_drive_id_0123456789"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "configs/002_sword3.yml").write_text(
                "segments:\n- name: 002_sword3_aria01\n  target_person: aria01\n"
                f"  ground_truth_dir: {file_id}\n  cameras:\n"
                f"  - id: cam01\n    pkl: {file_id}\n  - id: cam02\n    pkl: {file_id}\n",
                encoding="utf-8",
            )
            dataset_dir = root / "input" / "drive_benchmark" / "002_sword3"
            dataset_dir.mkdir(parents=True)
            (dataset_dir / "person_labels_report.json").write_text('{"persons": ["aria01"]}', encoding="utf-8")
            base_cfg = {"fusion": {"aotr": {"enabled": True}, "method": "aotr"}, "paths": {"fused_output_dir": "out"}}

            def fake_run_bf(cfg, brute_cfg, *, local_report_dir, workers):
                (Path(local_report_dir) / "brute_force_workers").mkdir(parents=True, exist_ok=True)
                from fusion_pipeline.aotr_benchmark import report_csv_name
                csv_path = Path(local_report_dir) / report_csv_name(cfg)
                with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    w.writerow(["Segment", "Protocol", "Cam Master", "Cam Slave"])
                    s = brute_cfg["segments"][0]
                    p = segment_protocol(cfg, s)
                    w.writerow([s["name"], p, "cam01", "cam02"])
                    w.writerow([s["name"], p, "cam02", "cam01"])
                return {s["name"]: [{}, {}]}

            with patch("run_drive_benchmark.ROOT", root), \
                    patch("sys.argv", ["run_drive_benchmark.py", "--local-only", "--cleanup"]), \
                    patch("run_drive_benchmark.load_config", return_value=base_cfg), \
                    patch("run_drive_benchmark.stage_segment", side_effect=lambda s, d, **kw: {**s, "ground_truth_dir": str(d), "_persons": ["aria01"]}) as st, \
                    patch("run_drive_benchmark.run_brute_force", side_effect=fake_run_bf):
                self.assertEqual(main(), 0)
                self.assertFalse(dataset_dir.exists())
                self.assertFalse((root / "output" / "drive_benchmark" / "002_sword3" / "brute_force_workers").exists())
                # Second run must skip without re-staging even though input cache was deleted
                self.assertEqual(main(), 0)
                self.assertEqual(st.call_count, 1)

    def test_report_write_retries_windows_lock_and_uses_single_fallback(self):
        import brute_force_runner as bfr
        with TemporaryDirectory() as tmp:
            old_dir, old_name = bfr.ACTIVE_LOCAL_REPORT_DIR, bfr.ACTIVE_REPORT_CSV_NAME
            bfr.ACTIVE_LOCAL_REPORT_DIR, bfr.ACTIVE_REPORT_CSV_NAME = Path(tmp), "rep.csv"
            try:
                sample = {"seg": [{"master": "cam01", "supplement": "cam02", "mpjpe": 10.0}]}
                with patch.object(Path, "replace", side_effect=PermissionError("locked")), \
                        patch("brute_force_runner.time.sleep"):
                    bfr.generate_spreadsheet_report(sample, "s", silent=True)
                    bfr.generate_spreadsheet_report(sample, "s", silent=True)
                csvs = sorted(p.name for p in Path(tmp).glob("*.csv"))
                self.assertEqual(csvs, ["rep_fallback.csv"])
            finally:
                bfr.ACTIVE_LOCAL_REPORT_DIR, bfr.ACTIVE_REPORT_CSV_NAME = old_dir, old_name

    def test_methods_runs_convex_l2_and_naive_on_single_stage_and_writes_compare(self):
        file_id = "1example_drive_id_0123456789"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "configs/002_sword3.yml").write_text(
                "segments:\n- name: 002_sword3_aria01\n  target_person: aria01\n"
                f"  ground_truth_dir: {file_id}\n  cameras:\n"
                f"  - id: cam01\n    pkl: {file_id}\n  - id: cam02\n    pkl: {file_id}\n",
                encoding="utf-8",
            )
            dataset_dir = root / "input" / "drive_benchmark" / "002_sword3"
            dataset_dir.mkdir(parents=True)
            (dataset_dir / "person_labels_report.json").write_text('{"persons": ["aria01"]}', encoding="utf-8")
            base_cfg = {"fusion": {"aotr": {"enabled": True}, "method": "convex_l2", "convex_l2": {}, "naive": {}, "adaptive_naive": {}},
                        "paths": {"fused_output_dir": "out"}}
            ran_methods = []

            def fake_run_bf(cfg, brute_cfg, *, local_report_dir, workers):
                m = cfg["fusion"]["method"]
                ran_methods.append(m)
                from fusion_pipeline.aotr_benchmark import report_csv_name
                csv_path = Path(local_report_dir) / report_csv_name(cfg)
                with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    w.writerow(["Segment", "Target Person", "Protocol", "Cam Master", "Cam Slave", "Evaluated Frames",
                                "pa-mpjpe.all_baseline", "pa-mpjpe.all_method", "mpjpe.all_baseline", "mpjpe.all_method",
                                "accel.baseline", "accel.method", "mble.baseline", "mble.method"])
                    s = brute_cfg["segments"][0]
                    p = segment_protocol(cfg, s)
                    val = {"convex_l2": 50.0, "naive": 60.0, "adaptive_naive": 55.0}[m]
                    for a, b in (("cam01", "cam02"), ("cam02", "cam01")):
                        w.writerow([s["name"], "aria01", p, a, b, 100, 70.0, val, 90.0, val + 10, 10.0, 5.0, 20.0, 20.0])
                return {s["name"]: [{}, {}]}

            with patch("run_drive_benchmark.ROOT", root), \
                    patch("sys.argv", ["run_drive_benchmark.py", "--local-only", "--methods", "convex_l2", "naive", "adaptive_naive", "--cleanup"]), \
                    patch("run_drive_benchmark.load_config", return_value=base_cfg), \
                    patch("run_drive_benchmark.stage_segment", side_effect=lambda s, d, **kw: {**s, "ground_truth_dir": str(d), "_persons": ["aria01"]}) as st, \
                    patch("run_drive_benchmark.run_brute_force", side_effect=fake_run_bf):
                self.assertEqual(main(), 0)
            self.assertEqual(ran_methods, ["convex_l2", "naive", "adaptive_naive"])
            self.assertEqual(st.call_count, 1)
            self.assertFalse(dataset_dir.exists())
            comp = root / "output" / "drive_benchmark" / "002_sword3" / "compare_convex_l2_vs_naive_adaptive_naive.csv"
            self.assertTrue(comp.is_file())
            txt = comp.read_text(encoding="utf-8-sig")
            self.assertIn("%dPA_vs_adaptive_naive", txt)
            self.assertIn("AVERAGE", txt)

    def test_auto_workers_reserves_one_core_for_csv_and_caps_by_ram(self):
        from run_drive_benchmark import _auto_workers
        with patch("run_gvhmr_pipeline.cpu_limit", return_value=32), patch("run_gvhmr_pipeline.mem_limit_gb", return_value=64.0):
            self.assertEqual(_auto_workers(), 31)
        with patch("run_gvhmr_pipeline.cpu_limit", return_value=1), patch("run_gvhmr_pipeline.mem_limit_gb", return_value=16.0):
            self.assertEqual(_auto_workers(), 1)
        with patch("run_gvhmr_pipeline.cpu_limit", return_value=32), patch("run_gvhmr_pipeline.mem_limit_gb", return_value=16.0):
            self.assertEqual(_auto_workers(), 8)

    def test_gvhmr_pipeline_reserve_cores_leaves_one_core_for_csv(self):
        import io
        from contextlib import redirect_stdout
        import run_gvhmr_pipeline as pipe
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "001_x.yml"
            cfg.write_text("segments:\n- name: 001_x_aria01\n  ground_truth_dir: /tmp/gt\n  cameras:\n  - id: cam01\n  - id: cam02\n", encoding="utf-8")
            buf = io.StringIO()
            with patch.object(pipe, "cpu_limit", return_value=32), \
                    patch.object(pipe, "mem_limit_gb", return_value=64.0), \
                    redirect_stdout(buf):
                pipe.main(["--seq", str(cfg), "--cpu-factor", "1", "--reserve-cores", "1", "--gb-per-worker", "1.5", "--dry-run", "--no-report"])
            out = buf.getvalue()
            self.assertIn("32 vCPU (chừa 1 core ghi CSV/OS)", out)
            self.assertIn("31 worker (tự chọn)", out)
