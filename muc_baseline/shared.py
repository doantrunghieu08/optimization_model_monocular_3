"""Helpers shared by the MUC baseline stages. numpy + stdlib (scipy in full_camera_root), Python 3.9: imported both by venv311
(jobs.py, fusion_pipeline/muc.py) and by the MUC conda env (infer.py).

Named shared.py, not common.py: infer.py runs inside MUC_BK, whose own package is called `common`.

Flow (one sequence YAML):
  jobs.py   (venv311)  units of run_method_comparison.build_units -> job.json: per (person, camera) view the
                       GVHMR frame ids, MUC crop boxes from the 2D keypoints, K estimate, video path;
                       per ordered pair (person, master, slave) the output file.
  infer.py  (MUC env)  stage 1, per view: SMPLer-X encoder + MUC's per-view fusion head -> logits and pose;
                       stage 2, per pair: softmax over the two views (exactly MUC's Fusion_Net), SMPL-X ->
                       SMPL joints of the evaluator, in the master camera frame.
  fusion.method=muc    (fusion_pipeline/muc.py) camera1 <- the pair file, then the usual evaluation.
"""
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# Bump when the stage-1 or stage-2 computation changes: stored in every npz, checked before reuse.
VIEW_REVISION = "muc_view_v1"
PAIR_REVISION = "muc_pair_v2"   # v2: root orientation in the full camera (v1 left it in the crop camera)

# MUC (common/pose_nets/config.py): crop 512x384 (h, w), body branch 256x192, virtual camera
# focal 5000 px with the principal point at the centre of the body branch.
INPUT_IMG_SHAPE = (512, 384)
INPUT_BODY_SHAPE = (256, 192)
VIRTUAL_FOCAL = (5000.0, 5000.0)
VIRTUAL_PRINCPT = (INPUT_BODY_SHAPE[1] / 2.0, INPUT_BODY_SHAPE[0] / 2.0)
# RICH test loader: keypoint box already padded 1.2x, then process_bbox(ratio=cfg.bbox_ratio * 0.833).
KEYPOINT_EXTEND = 1.2
BBOX_RATIO = 1.25 * 0.833


# ----------------------------------------------------------------------------- crop boxes
def keypoint_boxes(keypoints, conf_thr=0.3, extend=KEYPOINT_EXTEND, min_kpts=4):
    """(T, J, 3) keypoints (x, y, conf) -> (T, 4) xywh like MUC's get_bbox(extend_ratio=1.2);
    NaN rows where fewer than min_kpts joints have conf > conf_thr."""
    kp = np.asarray(keypoints, dtype=float)
    boxes = np.full((kp.shape[0], 4), np.nan)
    for t in range(kp.shape[0]):
        ok = (kp[t, :, 2] > conf_thr) & np.isfinite(kp[t, :, :2]).all(axis=1)
        if ok.sum() < min_kpts:
            continue
        x, y = kp[t, ok, 0], kp[t, ok, 1]
        cx, cy = (x.min() + x.max()) / 2.0, (y.min() + y.max()) / 2.0
        w, h = (x.max() - x.min()) * extend, (y.max() - y.min()) * extend
        boxes[t] = [cx - 0.5 * w, cy - 0.5 * h, w, h]
    return boxes


def sanitize_bbox(bbox, img_width, img_height):
    """MUC common/utils/preprocessing.sanitize_bbox."""
    x, y, w, h = bbox
    x1, y1 = max(0, x), max(0, y)
    x2 = min(img_width - 1, x1 + max(0, w - 1))
    y2 = min(img_height - 1, y1 + max(0, h - 1))
    if w * h > 0 and x2 > x1 and y2 > y1:
        return np.array([x1, y1, x2 - x1, y2 - y1])
    return None


def process_bbox(bbox, img_width, img_height, ratio=BBOX_RATIO):
    """MUC common/utils/preprocessing.process_bbox: clip, widen to the 384:512 aspect, scale by ratio."""
    bbox = sanitize_bbox(bbox, img_width, img_height)
    if bbox is None:
        return None
    w, h = bbox[2], bbox[3]
    c_x, c_y = bbox[0] + w / 2.0, bbox[1] + h / 2.0
    aspect_ratio = INPUT_IMG_SHAPE[1] / INPUT_IMG_SHAPE[0]
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    bbox[2], bbox[3] = w * ratio, h * ratio
    bbox[0], bbox[1] = c_x - bbox[2] / 2.0, c_y - bbox[3] / 2.0
    return bbox.astype(np.float32)


def fill_boxes(boxes):
    """Linear interpolation (edge hold) over NaN rows; raises when no row is valid."""
    boxes = np.array(boxes, dtype=float)
    valid = np.isfinite(boxes).all(axis=1)
    if not valid.any():
        raise ValueError("no frame has enough confident 2D keypoints for a crop box")
    t, idx = np.arange(len(boxes)), np.flatnonzero(valid)
    for c in range(boxes.shape[1]):
        boxes[:, c] = np.interp(t, idx, boxes[idx, c])
    return boxes


def muc_crop_boxes(keypoints, image_size, conf_thr=0.3):
    """(T, 4) processed crop boxes (xywh, aspect 384:512) and (T,) bool: True where the box comes from this
    frame's own keypoints, False where it was interpolated from neighbouring frames."""
    w_img, h_img = (float(v) for v in image_size)
    raw = keypoint_boxes(keypoints, conf_thr=conf_thr)
    out = np.full_like(raw, np.nan)
    for t in np.flatnonzero(np.isfinite(raw).all(axis=1)):
        b = process_bbox(raw[t].copy(), w_img, h_img)
        if b is not None:
            out[t] = b
    own = np.isfinite(out).all(axis=1)
    return fill_boxes(out), own


# ----------------------------------------------------------------------------- camera
def real_camera_translation(anchor, cam_trans, box, K, focal=VIRTUAL_FOCAL, princpt=VIRTUAL_PRINCPT,
                            body_size=(INPUT_BODY_SHAPE[1], INPUT_BODY_SHAPE[0])):
    """Translation that places MUC's body in the real (estimated-K) camera.

    MUC projects layer coordinates p (+ its cam_trans t) with a virtual camera of focal 5000 px in the
    192x256 body crop. The crop is the processed box (x, y, w, h) of the full image, so in full-image
    pixels that camera has focal F = 5000 * w / 192 and principal point (x, y) + (96, 128) * w / 192.
    The anchor (e.g. pelvis) keeps its pixel position and its image scale in camera K:
        u = F (p + t)_xy / (p + t)_z + P,   d = (p + t)_z * f / F,   X = ((u - c) / f * d, d),
    and the returned translation is X - p. With K equal to the virtual camera this is exactly t.
    anchor, cam_trans: (T, 3); box: (T, 4); K: (3, 3) or (T, 3, 3)."""
    p = np.asarray(anchor, float).reshape(-1, 3)
    q = p + np.asarray(cam_trans, float).reshape(-1, 3)
    box = np.asarray(box, float).reshape(-1, 4)
    K = np.asarray(K, float)
    K = np.broadcast_to(K, (len(p), 3, 3)) if K.ndim == 2 else K
    sx, sy = box[:, 2] / body_size[0], box[:, 3] / body_size[1]
    Fx, Fy = focal[0] * sx, focal[1] * sy
    Px, Py = box[:, 0] + princpt[0] * sx, box[:, 1] + princpt[1] * sy
    u = Fx * q[:, 0] / q[:, 2] + Px
    v = Fy * q[:, 1] / q[:, 2] + Py
    fx, fy, cx, cy = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
    d = q[:, 2] * np.sqrt((fx * fy) / (Fx * Fy))
    X = np.stack([(u - cx) / fx * d, (v - cy) / fy * d, d], axis=1)
    return X - p


def crop_axis_rotation(box, K, princpt=VIRTUAL_PRINCPT, body_size=(INPUT_BODY_SHAPE[1], INPUT_BODY_SHAPE[0])):
    """(T, 3, 3) rotations from MUC's virtual crop camera to the full-image camera K: the smallest rotation taking the
    optical axis (0, 0, 1) to the ray through the crop's principal point (its centre). Identity when that point is the
    principal point of K. box: (T, 4); K: (3, 3) or (T, 3, 3)."""
    box, K = np.asarray(box, float).reshape(-1, 4), np.asarray(K, float)
    K = np.broadcast_to(K, (len(box), 3, 3)) if K.ndim == 2 else K
    u = box[:, 0] + princpt[0] * box[:, 2] / body_size[0]
    v = box[:, 1] + princpt[1] * box[:, 3] / body_size[1]
    d = np.stack([(u - K[:, 0, 2]) / K[:, 0, 0], (v - K[:, 1, 2]) / K[:, 1, 1], np.ones(len(box))], axis=1)
    x, y, z = (d / np.linalg.norm(d, axis=1, keepdims=True)).T
    c = 1.0 / (1.0 + z)   # z > 0: the crop is in front of the camera
    return np.stack([np.stack([1 - c * x * x, -c * x * y, x], 1),
                     np.stack([-c * x * y, 1 - c * y * y, y], 1),
                     np.stack([-x, -y, z], 1)], axis=1)


def full_camera_root(root, box, K):
    """MUC's root orientation (T, 3) axis-angle, given in its crop camera, in the full-image camera K. The network only
    sees the crop, so a person away from the image centre looks turned by the angle of the crop's ray; GVHMR's
    orientation is already in the full camera. Uses the estimated K only, no GT and no real calibration."""
    from scipy.spatial.transform import Rotation
    root = np.asarray(root, float).reshape(-1, 3)
    if not len(root):
        return root
    return (Rotation.from_matrix(crop_axis_rotation(box, K)) * Rotation.from_rotvec(root)).as_rotvec()


# ----------------------------------------------------------------------------- files
def view_npz(pred_dir, sequence, person, camera):
    return Path(pred_dir) / sequence / "views" / person / f"{camera}.npz"


def _association_dir(pred_dir, sequence, association):
    """Pair files and job.json of association.method=track_assoc live in their own folder (their Slave view can be
    another track), so they never overwrite the oracle ones. Views are shared: each names its own tracks."""
    base = Path(pred_dir) / sequence
    return base if association == "oracle" else base / association


def pair_npz(pred_dir, sequence, person, master, slave, association="oracle"):
    return _association_dir(pred_dir, sequence, association) / person / f"{master}_{slave}.npz"


def job_json(pred_dir, sequence, association="oracle"):
    return _association_dir(pred_dir, sequence, association) / "job.json"


def track_view_name(tracks):
    """'person' name of a view that is no person's own view: the Slave tracks track-assoc matched."""
    return "track_" + "+".join(sorted(str(t) for t in tracks))


def fingerprint(obj):
    import hashlib
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def npz_meta(path):
    """The JSON 'meta' record stored in a view/pair npz, or None when the file is absent or unreadable."""
    try:
        with np.load(str(path), allow_pickle=False) as z:
            return json.loads(str(z["meta"]))
    except (OSError, KeyError, ValueError):
        return None


def stale_results(out_dir):
    """Message when out_dir holds MUC scores made from pair files of another PAIR_REVISION, else None. Finished pairs
    are not scored again, so resuming would keep the old numbers."""
    import csv
    out_dir = Path(out_dir)
    try:
        old = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8")).get("muc_revision", "muc_pair_v1")
    except (OSError, ValueError):
        old = "muc_pair_v1"
    if old == PAIR_REVISION:
        return None
    for f in sorted(out_dir.glob("results_w*.csv")):
        with open(f, encoding="utf-8", newline="") as fh:
            if any(str(r.get("method", "")).split("@")[0] == "muc" and str(r.get("status", "")).startswith("ok")
                   for r in csv.DictReader(fh)):
                return (f"{out_dir} holds MUC scores of {old}, the code now makes {PAIR_REVISION} (root orientation in "
                        f"the full camera). Move it away and rerun: mv {out_dir} {out_dir}_{old}")
    return None


# ----------------------------------------------------------------------------- video table
DRIVE_ID = re.compile(r"^[A-Za-z0-9_-]{20,}$")


def drive_id(text):
    """Drive file ID from an ID or a Drive link; None for anything else (e.g. a local path)."""
    s = str(text or "").strip()
    for pat in (r"/file/d/([A-Za-z0-9_-]{20,})", r"[?&]id=([A-Za-z0-9_-]{20,})", r"/d/([A-Za-z0-9_-]{20,})"):
        m = re.search(pat, s)
        if m:
            return m.group(1)
    return s if DRIVE_ID.match(s) else None


def drive_folder_id(text):
    """Drive FOLDER ID from a folder link (.../drive/folders/<id>), else None: a folder is not a video file."""
    m = re.search(r"/folders/([A-Za-z0-9_-]{20,})", str(text or ""))
    return m.group(1) if m else None


def camera_id(text):
    """'01', '1', '1.0', 'cam01', 'CAM1' -> 'cam01'."""
    s = str(text or "").strip().lower()
    m = re.fullmatch(r"(?:cam)?(\d+)(?:\.0+)?", s)
    return f"cam{int(m.group(1)):02d}" if m else s


def _xlsx_rows(path):
    """Rows (lists of strings) of every sheet of an .xlsx, stdlib only (venv311 has no openpyxl)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    z = zipfile.ZipFile(str(path))
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}

    def col(ref):
        n = 0
        for ch in re.match(r"[A-Z]+", ref).group():
            n = n * 26 + ord(ch) - 64
        return n - 1

    sheets = []
    for sh in wb.find("m:sheets", ns):
        target = rels[sh.get(f"{{{ns['r']}}}id")].lstrip("/")
        root = ET.fromstring(z.read(target if target.startswith("xl/") else "xl/" + target))
        rows = []
        for r in root.iter(f"{{{ns['m']}}}row"):
            vals = {}
            for c in r.findall("m:c", ns):
                v, t = c.find("m:v", ns), c.get("t")
                if t == "inlineStr":
                    txt = "".join(x.text or "" for x in c.iter(f"{{{ns['m']}}}t"))
                elif v is None:
                    txt = ""
                elif t == "s":
                    txt = shared[int(v.text)]
                else:
                    txt = v.text or ""
                vals[col(c.get("r"))] = txt
            if vals:
                rows.append([vals.get(i, "") for i in range(max(vals) + 1)])
        sheets.append(rows)
    return sheets


def read_video_table(path, video_columns=("original_video", "video", "video_id", "video_path"), conflicts=None):
    """{(action, 'camXX'): Drive ID or path} from a .xlsx / .csv / .tsv with columns action, cam and a video
    column (first of video_columns present), e.g. configs/harmony4D-train.xlsx. Blank cells are skipped;
    the first row wins when an (action, cam) repeats. conflicts (a list): gets (action, cam, kept, other) for
    every repeat that points to a different video."""
    import csv
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        sheets = _xlsx_rows(path)
    else:
        delim = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
        with open(path, encoding="utf-8-sig", newline="") as f:
            sheets = [list(csv.reader(f, delimiter=delim))]
    table = {}
    for rows in sheets:
        head_i = next((i for i, r in enumerate(rows[:20])
                       if {"action", "cam"} <= {str(c).strip().lower() for c in r}), None)
        if head_i is None:
            continue
        head = [str(c).strip().lower() for c in rows[head_i]]
        vcol = next((head.index(c) for c in video_columns if c in head), None)
        if vcol is None:
            continue
        ia, ic = head.index("action"), head.index("cam")
        for r in rows[head_i + 1:]:
            r = list(r) + [""] * (len(head) - len(r))
            action, cam, value = str(r[ia]).strip().lower(), camera_id(r[ic]), str(r[vcol]).strip()
            if action and cam and value:
                kept = table.setdefault((action, cam), value)
                if conflicts is not None and (drive_id(kept) or kept) != (drive_id(value) or value):
                    conflicts.append((action, cam, kept, value))
    if not table:
        raise ValueError(f"{path}: no sheet has the columns action, cam and one of {list(video_columns)}")
    return table
