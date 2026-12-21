"""MUC stage, part 2 (MUC conda env, Python 3.9, CUDA GPU): run MUC on job.json files from muc_baseline/jobs.py.

  <muc env>/bin/python muc_baseline/infer.py --job output_muc/predictions/013_grappling2/job.json \\
      --muc-root /workspace/MUC_BK [--batch 32] [--selftest 4]

Released MUC code (github bkhnk48/MUC_BK, test.py + common/pose_nets/fuse.py), split so each view is run once:
  stage 1, per (person, camera) view: the RICH test-loader crop (MUC's own augmentation(img, bbox, 'test'),
    512x384, /255), SMPLer-X-B encoder, then Fusion_Net's per-view head (body_conv/body_code/body_att/body_out
    + hand_conv/hand_code/hand_att), giving per-joint attention logits (156) next to the view's local pose
    (body 63 | lhand 45 | rhand 45 | jaw 3), root pose and cam_trans. Weights: smpler_x_b32 encoder loaded like
    test.py, then rich.pt (or human36m*.pt) over the encoder and the head, like net.load_state_dict.
  stage 2, per ordered pair (person, master, slave): softmax over the two views' logits and weighted sum of
    the local pose: Fusion_Net's only cross-view step. Shape/expression: the released fuse.py overwrites the
    predicted shapes with softmax(ones) (line 398), so its fused betas and expression are 1/V for every input;
    kept as is (1/2). Root pose and cam_trans from the master view (MUC has no common frame or translation).
    The root pose is relative to the crop camera: it is turned into the full camera of the job's K
    (shared.full_camera_root), the frame of GVHMR's orientation and of the evaluator.
    SMPL-X (MUC's neutral layer) -> SMPL by deformation transfer (smplx2smpl_deftrafo_setup.pkl) -> the
    evaluator's joint regressor + face vertices, placed in the master camera with the job's K
    (shared.real_camera_translation). Saved as <pred-dir>/<seq>/<person>/<master>_<slave>.npz.
--selftest N compares, on N frames of the first pair, this split against the original Fusion_Net.forward
(SRN included; needs trimesh) and the crops against a full-frame load_img + augmentation.
"""
import argparse
import json
import os
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FUSION_CKPT_DIRS = ("", "common/pose_nets/human_model_files", "common/pose_nets/pretrained_models", "pretrained_models")
ENCODER_CKPT = "common/pose_nets/pretrained_models/smpler_x_b32.pth.tar"
HMF = "common/utils/human_model_files"
DEFTRAFO = "smplx2smpl_deftrafo_setup.pkl"
HEAD_MODULES = ("body_conv", "body_code", "body_att", "body_out", "hand_conv", "hand_code", "hand_att")
NOTES = []   # stand-ins used, printed once


def log(msg):
    print(f"[muc {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- checks before torch
def find_fusion_ckpt(muc_root, name, explicit=None):
    if explicit:
        return Path(explicit) if Path(explicit).is_file() else None
    for d in FUSION_CKPT_DIRS:
        folder = Path(muc_root) / d
        hits = [folder / "rich.pt"] if name == "rich" else sorted(folder.glob("human36m*.pt"))
        for h in hits:
            if h.is_file():
                return h
    return None


def find_deftrafo(muc_root, explicit=None):
    cands = [Path(explicit)] if explicit else [Path(muc_root) / HMF / "smplx" / DEFTRAFO, Path(muc_root) / HMF / DEFTRAFO,
                                                Path(muc_root) / HMF / "transfer" / DEFTRAFO, Path(muc_root) / DEFTRAFO]
    return next((c for c in cands if c.is_file()), None)


def preflight(a, ckpt_name):
    """All problems at once (empty list = ready)."""
    problems = []
    if int(np.__version__.split(".")[0]) >= 2:
        problems.append(f"numpy {np.__version__}: torch 1.12 and chumpy need numpy<2 -> "
                        f"{sys.executable} -m pip install numpy==1.23.5")
    root = Path(a.muc_root)
    if not (root / "common" / "pose_nets" / "fuse.py").is_file():
        problems.append(f"--muc-root {root}: not a MUC_BK checkout (common/pose_nets/fuse.py missing)")
        return problems
    need = [ENCODER_CKPT, f"{HMF}/smplx/SMPLX_NEUTRAL.npz", f"{HMF}/smplx/SMPLX_MALE.npz", f"{HMF}/smplx/SMPLX_FEMALE.npz",
            f"{HMF}/smplx/SMPLX_to_J14.pkl", f"{HMF}/smplx/MANO_SMPLX_vertex_ids.pkl",
            f"{HMF}/smplx/SMPL-X__FLAME_vertex_ids.npy", f"{HMF}/smpl/SMPL_NEUTRAL.pkl",
            "common/pose_nets/transformer_utils/configs/smpler_x/encoder/body_encoder_base.py"]
    problems += [f"missing {root / p}" for p in need if not (root / p).is_file()]
    if not find_fusion_ckpt(root, ckpt_name, a.fusion_ckpt):
        problems.append(f"no MUC {ckpt_name} checkpoint ({'rich.pt' if ckpt_name == 'rich' else 'human36m*.pt'}) "
                        f"in {', '.join(str(root / d) for d in FUSION_CKPT_DIRS)}")
    if not find_deftrafo(root, a.deftrafo):
        problems.append(f"no {DEFTRAFO} (SMPL-X -> SMPL deformation transfer, github.com/vchoutas/smplx "
                        f"transfer_model) in {root / HMF / 'smplx'}")
    return problems


# ----------------------------------------------------------------------------- MUC setup
def stub_module(name, attrs=(), why=""):
    """Import-only stand-in for a package MUC imports at module level but never calls during inference."""
    def missing(*_a, **_k):
        raise RuntimeError(f"{name} is a stand-in ({why}); install it to use this function")
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        if sub not in sys.modules:
            sys.modules[sub] = types.ModuleType(sub)
        if i > 1:
            setattr(sys.modules[".".join(parts[:i - 1])], parts[i - 1], sys.modules[sub])
    for attr in attrs:
        setattr(sys.modules[name], attr, missing)
    NOTES.append(f"{name}: not installed, import-only stand-in ({why})")


def ensure_imports():
    try:
        import pytorchltr.loss  # noqa: F401
    except ImportError:
        stub_module("pytorchltr.loss", ["LambdaNDCGLoss2"], "fuse.py imports it for a training loss")
    try:
        import pytorch3d.transforms  # noqa: F401
    except ImportError:
        stub_module("pytorch3d.transforms",
                    ["axis_angle_to_matrix", "axis_angle_to_quaternion", "euler_angles_to_matrix",
                     "matrix_to_euler_angles", "matrix_to_quaternion", "matrix_to_rotation_6d",
                     "quaternion_to_axis_angle", "quaternion_to_matrix", "rotation_6d_to_matrix"],
                    "common/utils/transforms.py imports it; inference uses geometry.rotation_matrix_to_angle_axis")


def human_model_path(muc_root):
    """MUC's human_model_files, or (when the gendered SMPL pkl are absent) a mirror where SMPL_MALE/FEMALE
    point to SMPL_NEUTRAL: human_models.py builds those layers at import, but only dataset GT code uses them."""
    hmf = Path(muc_root) / HMF
    smpl = hmf / "smpl"
    if all((smpl / f"SMPL_{g}.pkl").is_file() for g in ("MALE", "FEMALE")):
        return hmf
    mirror = Path(os.environ.get("TMPDIR", "/tmp")) / "muc_human_model_files"
    (mirror / "smpl").mkdir(parents=True, exist_ok=True)
    for item in hmf.iterdir():
        if item.name != "smpl" and not (mirror / item.name).exists():
            (mirror / item.name).symlink_to(item)
    for item in smpl.iterdir():
        if not (mirror / "smpl" / item.name).exists():
            (mirror / "smpl" / item.name).symlink_to(item)
    for g in ("MALE", "FEMALE"):
        if not (mirror / "smpl" / f"SMPL_{g}.pkl").exists():
            (mirror / "smpl" / f"SMPL_{g}.pkl").symlink_to(smpl / "SMPL_NEUTRAL.pkl")
    NOTES.append(f"SMPL_MALE/FEMALE.pkl absent: {mirror} uses SMPL_NEUTRAL for them (unused by inference)")
    return mirror


def alias_missing_config_old():
    """transformer_utils/mmpose/models/utils/transformer.py imports cfg from common.pose_nets.config_old, which the
    released repo (AbsterZhu/MUC, bkhnk48/MUC_BK) does not contain and which that file never uses: point the name at
    common.pose_nets.config. A real config_old.py, if present, is imported as is."""
    import importlib.util
    if importlib.util.find_spec("common.pose_nets.config_old") is not None:
        return False
    import common.pose_nets.config as config
    sys.modules["common.pose_nets.config_old"] = config
    NOTES.append("common/pose_nets/config_old.py absent: aliased to config.py (transformer.py imports it, unused)")
    return True


def encoder_config_without_missing_base(path, out_dir):
    """The encoder config (transformer_utils/configs/smpler_x/encoder/body_encoder_*.py) lists
    ../../../../_base_/default_runtime.py and _base_/datasets/coco.py, i.e. common/pose_nets/_base_/, which the
    released repo does not contain (SMPLer-X keeps them in main/_base_/). get_model only builds vit_cfg.model; the
    bases feed the training `data` section alone (dataset_info). If a base is missing, return a copy in out_dir
    without the _base_ list and with its {{_base_.*}} placeholders set to None, and the missing names."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    m = re.search(r"^_base_\s*=\s*\[(.*?)\]", text, re.S | re.M)
    if not m:
        return path, []
    missing = [b for b in re.findall(r"['\"]([^'\"]+)['\"]", m.group(1)) if not (path.parent / b).is_file()]
    if not missing:
        return path, []
    body = re.sub(r"\{\{\s*_base_\.[\w.]+\s*\}\}", "None", text[:m.start()] + text[m.end():])
    out = Path(out_dir) / path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# {path} without its missing _base_ files (they only feed the training data section)\n"
                   + body, encoding="utf-8")
    return out, missing


def setup_muc(a, ckpt_name):
    """Import MUC like test.py does and return the models."""
    muc_root = Path(a.muc_root).resolve()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    sys.path[:] = [str(muc_root)] + [p for p in sys.path if Path(p or ".").resolve() != HERE]
    os.chdir(muc_root)
    ensure_imports()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("MUC needs a CUDA GPU (its code calls .cuda() everywhere): run on a GPU pod")
    from common.pose_nets.config import cfg
    cfg.set_args(str(a.gpu))
    cfg.set_additional_args(encoder_setting="base", dataset=ckpt_name, srn_loss=True, jrn_loss=True, froze=True,
                            full_test=False, num_thread=1, end_epoch=1)
    cfg.human_model_path = str(human_model_path(muc_root))
    alias_missing_config_old()
    enc_cfg, missing_base = encoder_config_without_missing_base(
        cfg.encoder_config_file, Path(os.environ.get("TMPDIR", "/tmp")) / "muc_encoder_config")
    if missing_base:
        cfg.encoder_config_file = str(enc_cfg)
        NOTES.append(f"encoder config bases absent {missing_base}: built from {enc_cfg} (same model dict)")
    from common.utils.human_models import smpl_x
    from common.pose_nets.smpler_x import get_model

    encoder = get_model("test")
    log(f"encoder weights: {cfg.pretrained_model_path}")
    ckpt = torch.load(cfg.pretrained_model_path, map_location="cpu")
    state = {}
    for k, v in ckpt["network"].items():   # same renames as test.py
        k = k.replace("module.backbone", "module.encoder").replace("body_rotation_net", "body_regressor") \
             .replace("hand_rotation_net", "hand_regressor")
        state[k.replace("module.", "")] = v
    encoder.load_state_dict(state, strict=False)
    fusion_path = find_fusion_ckpt(muc_root, ckpt_name, a.fusion_ckpt)
    log(f"MUC weights: {fusion_path}")
    fusion_sd = torch.load(str(fusion_path), map_location="cpu")
    enc_sd = {k[len("encoder."):]: v for k, v in fusion_sd.items() if k.startswith("encoder.")}
    missing, unexpected = encoder.load_state_dict(enc_sd, strict=False)
    n_params = len(encoder.state_dict())
    loaded = n_params - len(missing)
    log(f"  encoder: {loaded}/{n_params} tensors from {fusion_path.name}, {len(unexpected)} unused")
    if loaded < 0.9 * n_params:
        raise SystemExit(f"{fusion_path}: only {loaded}/{n_params} encoder tensors match (missing e.g. "
                         f"{list(missing)[:3]}, unused e.g. {list(unexpected)[:3]})")
    head = make_head(cfg, smpl_x)
    head_sd = {k: v for k, v in fusion_sd.items() if k.split(".")[0] in HEAD_MODULES}
    head.load_state_dict(head_sd, strict=True)
    encoder = encoder.cuda().eval()
    head = head.cuda().eval()
    log(f"GPU: {torch.cuda.get_device_name(0)}")
    tag = f"MUC(smpler_x_b32+{fusion_path.name})"
    return {"torch": torch, "cfg": cfg, "smpl_x": smpl_x, "encoder": encoder, "head": head,
            "fusion_sd": fusion_sd, "fusion_path": fusion_path, "tag": tag, "missing_encoder_keys": len(missing)}


def make_head(cfg, smpl_x):
    """Fusion_Net's per-view layers (fuse.py __init__) and their forward (fuse.py lines 266-316)."""
    import torch
    from torch import nn
    from common.pose_nets.layer import make_conv_layers, make_linear_layers

    class ViewHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.body_joint_num = len(smpl_x.pos_joint_part["body"])
            hm, hhm = cfg.output_hm_shape, cfg.output_hand_hm_shape
            self.body_conv = make_conv_layers([cfg.feat_dim, self.body_joint_num + 2],
                                              kernel=1, stride=1, padding=0, bnrelu_final=True)
            self.body_code = make_linear_layers([cfg.feat_dim, 512], relu_final=True)
            self.body_att = make_linear_layers([(self.body_joint_num + 2) * (512 + hm[1] * hm[2]), 1024],
                                               relu_final=True)
            self.body_out = make_linear_layers([1024, 512, 66], relu_final=False)
            self.hand_conv = make_conv_layers([cfg.feat_dim, 2], kernel=1, stride=1, padding=0, bnrelu_final=True)
            self.hand_code = make_linear_layers([cfg.feat_dim, hhm[1] * hhm[2]], relu_final=True)
            self.hand_att = make_linear_layers([4 * (hhm[1] * hhm[2]) * 2, 512, 90], relu_final=False)

        def forward(self, single_out):
            img_feat = single_out["img_feat"]
            batch_size = img_feat.shape[0]
            hand_feat = single_out["hand_feat"]
            body_pose_token = single_out["body_pose_token"]
            hand_pose_token = single_out["hand_pose_token"]
            cam_token = single_out["cam_token"].view(batch_size, 1, -1)
            jaw_pose_token = single_out["jaw_pose_token"].view(batch_size, 1, -1)
            body_feat = self.body_conv(img_feat).view(batch_size, self.body_joint_num + 2, -1)
            body_pose_token = torch.cat((body_pose_token, jaw_pose_token, cam_token), 1)
            body_pose_token = self.body_code(body_pose_token)
            body_attention = self.body_att(torch.cat((body_pose_token, body_feat), 2).view(batch_size, -1))
            pose_weight = self.body_out(body_attention).view(1, batch_size, -1)
            hand_feat = self.hand_conv(hand_feat).view(batch_size * 2, 2, -1)
            hand_feat = torch.cat((hand_feat[:batch_size], hand_feat[batch_size:]), 1)
            hand_pose_token = torch.cat((hand_pose_token[:, :1, :], cam_token, hand_pose_token[:, 1:, :], cam_token), 1)
            hand_pose_token = self.hand_code(hand_pose_token)
            hand_attention = self.hand_att(torch.cat((hand_pose_token, hand_feat), 2).view(1, batch_size, -1))
            pose_weight = torch.cat((pose_weight[:, :, :63], hand_attention, pose_weight[:, :, 63:]), 2)
            return pose_weight[0]   # (B, 156) logits; softmax over views happens in stage 2

    return ViewHead()


# ----------------------------------------------------------------------------- stage 1: views
def crop_reference(frame_bgr, box):
    """MUC's RICH test crop, verbatim: load_img (BGR->RGB float32), augmentation(img, bbox, 'test'),
    ToTensor()/255. Copies the whole frame (slow on 4K): used by --selftest only."""
    from common.utils.preprocessing import augmentation
    img = frame_bgr[:, :, ::-1].astype(np.float32)
    patch, _, _, _, _ = augmentation(img, np.asarray(box, np.float32), "test")
    return np.ascontiguousarray(patch.astype(np.float32).transpose(2, 0, 1)) / 255.0


def crop(frame_bgr, box):
    """Same crop as crop_reference, warping only the window the patch samples (MUC's own transform,
    gen_trans_from_patch_cv, shifted by the window origin), so a 4K frame is never copied."""
    import cv2
    from common.utils.preprocessing import gen_trans_from_patch_cv
    from muc_baseline.shared import INPUT_IMG_SHAPE
    h_out, w_out = INPUT_IMG_SHAPE
    b = np.asarray(box, np.float32)
    c_x, c_y, bw, bh = float(b[0] + 0.5 * b[2]), float(b[1] + 0.5 * b[3]), float(b[2]), float(b[3])
    trans = gen_trans_from_patch_cv(c_x, c_y, bw, bh, w_out, h_out, 1.0, 0.0)
    H, W = frame_bgr.shape[:2]
    x0, y0 = max(0, int(np.floor(c_x - bw / 2)) - 2), max(0, int(np.floor(c_y - bh / 2)) - 2)
    x1, y1 = min(W, int(np.ceil(c_x + bw / 2)) + 3), min(H, int(np.ceil(c_y + bh / 2)) + 3)
    if x1 <= x0 or y1 <= y0:   # box entirely outside the frame: MUC would see black
        return np.zeros((3, h_out, w_out), np.float32)
    region = frame_bgr[y0:y1, x0:x1, ::-1].astype(np.float32)
    t2 = trans.astype(np.float64)
    t2[:, 2] += t2[:, :2] @ np.array([x0, y0], np.float64)
    patch = cv2.warpAffine(region, t2, (int(w_out), int(h_out)), flags=cv2.INTER_LINEAR)
    patch = np.clip(patch, 0, 255).astype(np.float32)
    return np.ascontiguousarray(patch.transpose(2, 0, 1)) / np.float32(255.0)


def encode(m, batch):
    """(B, 3, 512, 384) float32 -> per-view arrays."""
    torch = m["torch"]
    with torch.no_grad():
        x = torch.from_numpy(np.stack(batch)).float().cuda()
        _, out = m["encoder"]({"img": x}, {}, {}, "test")
        logits = m["head"](out)
        pose = torch.cat((out["smplx_body_pose"], out["smplx_lhand_pose"], out["smplx_rhand_pose"],
                          out["smplx_jaw_pose"]), 1)
        res = {"logits": logits, "pose": pose, "root": out["smplx_root_pose"], "cam_trans": out["cam_trans"],
               "shape": out["smplx_shape"], "expr": out["smplx_expr"]}
        return {k: v.float().cpu().numpy() for k, v in res.items()}


def save_npz(path, **arrays):
    """Atomic write (a killed run never leaves a half file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def run_views(m, job, batch_size):
    import cv2
    from muc_baseline.shared import npz_meta
    todo = [v for v in job["views"] if v.get("todo") and (npz_meta(v["out"]) or {}).get("fingerprint") != v["fingerprint"]]
    by_video = {}
    for v in todo:
        by_video.setdefault(v["video"], []).append(v)
    for vi, (video, views) in enumerate(sorted(by_video.items())):
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video {video}")
        wv, hv = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        need, res, scale = {}, [], []
        for k, v in enumerate(views):
            wk, hk = v["image_size"]
            sx, sy = wv / wk, hv / hk
            if abs(sx - sy) > 1e-3 * sx:
                raise RuntimeError(f"{video}: {wv:.0f}x{hv:.0f} is not a rescale of image_size {wk:.0f}x{hk:.0f}")
            scale.append(sx)
            for row, f in enumerate(v["frame_ids"]):
                need.setdefault(int(f), []).append((k, row))
            res.append({key: np.zeros((len(v["frame_ids"]), d), np.float32) for key, d in
                        (("logits", 156), ("pose", 156), ("root", 3), ("cam_trans", 3), ("shape", 10), ("expr", 10))})
        last = max(need)
        if n_video and abs(n_video - (last + 1)) > 1:
            log(f"  WARNING {Path(video).name}: {n_video} frames, GVHMR frame ids end at {last}: is this the video "
                "GVHMR ran on? (frame ids are video frame indices)")
        log(f"[{vi + 1}/{len(by_video)}] {Path(video).name}: {', '.join(v['person'] for v in views)} "
            f"({views[0]['camera']}), {len(need)} frames, {wv:.0f}x{hv:.0f}")
        queue, t0 = [], time.time()

        def flush():
            out = encode(m, [q[2] for q in queue])
            for i, (k, row, _) in enumerate(queue):
                for key in res[k]:
                    res[k][key][row] = out[key][i]
            queue.clear()

        for f in range(last + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"{video} ended at frame {f}; GVHMR frame ids go up to {last}")
            if f not in need:
                continue
            for k, row in need[f]:
                box = np.asarray(views[k]["boxes"][row], float) * scale[k]
                queue.append((k, row, crop(frame, box)))
            if len(queue) >= batch_size:
                flush()
        if queue:
            flush()
        cap.release()
        for k, v in enumerate(views):
            meta = {"revision": job["view_revision"], "fingerprint": v["fingerprint"], "model": m["tag"],
                    "sequence": job["sequence"], "person": v["person"], "camera": v["camera"], "video": video,
                    "video_frames": n_video, "own_box_frames": v.get("own_box_frames")}
            save_npz(v["out"], frame_ids=np.asarray(v["frame_ids"], np.int64), box=np.asarray(v["boxes"], np.float32),
                     K=np.asarray(v["K"], np.float64), meta=np.array(json.dumps(meta)), **res[k])
        log(f"  {len(need)} frames in {time.time() - t0:.0f} s")
    return len(todo)


# ----------------------------------------------------------------------------- stage 2: pairs
def load_smpl_maps(muc_root, regressor, explicit=None):
    """(R, F): SMPL-X vertices -> evaluator joints (21) and face points (5), through deformation transfer."""
    import pickle
    path = find_deftrafo(muc_root, explicit)
    with open(path, "rb") as f:
        setup = pickle.load(f, encoding="latin1")
    mtx = setup["mtx"] if isinstance(setup, dict) else setup
    mtx = mtx.tocsr() if hasattr(mtx, "tocsr") else np.asarray(mtx)
    if mtx.shape[1] == 2 * 10475:   # [vertices | normals]: transfer_model drops the normal half (use_normal=False)
        mtx = mtx[:, :10475]
    if mtx.shape != (6890, 10475):
        raise SystemExit(f"{path}: deformation transfer matrix {mtx.shape}, expected (6890, 10475)")
    J = np.load(regressor["path"])[regressor["indices"]]                  # (21, 6890)
    R = np.asarray((mtx.T @ J.T).T, np.float64)                           # (21, 10475)
    face_ids = list(regressor["face_vertex_ids"].values())
    F = np.asarray(mtx[face_ids].todense() if hasattr(mtx, "todense") else mtx[face_ids], np.float64)   # (5, 10475)
    return R, F, path


def fuse_views(m, vm, vs):
    """Stage 2 core: softmax over the two views' logits -> fused local pose; betas/expression 1/V."""
    torch = m["torch"]
    logits = torch.from_numpy(np.stack([vm["logits"], vs["logits"]])).float()
    w = torch.nn.Softmax(dim=0)(logits)
    pose = torch.sum(torch.from_numpy(np.stack([vm["pose"], vs["pose"]])).float() * w, 0)
    return pose.numpy(), w.numpy()


def body_points(torch, layer, pose, root, cam_trans, box, K, R, F, device="cuda", chunk=256):
    """Fused local pose (T, 156) + root in the camera of K + master cam_trans/box -> evaluator joints (T, J, 3), face points
    (T, 5, 3) and the translation (T, 3), in the camera of K. layer: MUC's neutral SMPL-X layer (no
    internal parameters); R, F: SMPL-X vertices -> joints / face points (torch, on device)."""
    from muc_baseline.shared import real_camera_translation
    n = len(pose)
    joints, face, transl = np.zeros((n, R.shape[0], 3)), np.zeros((n, F.shape[0], 3)), np.zeros((n, 3))
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            P = torch.from_numpy(np.asarray(pose[s:e])).float().to(device)
            half = torch.full((e - s, 10), 0.5).float().to(device)   # released fuse.py: betas = expression = 1/V
            zero = torch.zeros((e - s, 3)).float().to(device)
            out = layer(betas=half, body_pose=P[:, :63], global_orient=torch.from_numpy(np.asarray(root[s:e])).float().to(device),
                        right_hand_pose=P[:, 108:153], left_hand_pose=P[:, 63:108], jaw_pose=P[:, 153:156],
                        leye_pose=zero, reye_pose=zero, expression=half)
            pelvis = out.joints[:, 0].cpu().numpy().astype(np.float64)
            t = real_camera_translation(pelvis, cam_trans[s:e], box[s:e], K)
            verts = out.vertices + torch.from_numpy(t).float().to(device)[:, None, :]
            joints[s:e] = torch.einsum("jv,tvc->tjc", R, verts).cpu().numpy()
            face[s:e] = torch.einsum("fv,tvc->tfc", F, verts).cpu().numpy()
            transl[s:e] = t
    return joints, face, transl


def slave_view_key(pair):
    """(person, camera) of the pair's Slave view. Under association.method=track_assoc (jobs.py) it can be another
    person's view or a 'track_<ids>' view: the tracks matched to the Master's."""
    return pair.get("slave_view", pair["person"]), pair["slave"]


def run_pairs(m, job, R, F):
    torch = m["torch"]
    from muc_baseline.shared import full_camera_root, npz_meta
    import copy
    layer = copy.deepcopy(m["smpl_x"].layer["neutral"]).cuda()
    names = job["regressor"]["names"]
    face_names = list(job["regressor"]["face_vertex_ids"])
    views = {(v["person"], v["camera"]): v["out"] for v in job["views"]}
    Rt, Ft = torch.from_numpy(R).float().cuda(), torch.from_numpy(F).float().cuda()
    n_done = 0
    for i, p in enumerate(job["pairs"]):
        if (npz_meta(p["out"]) or {}).get("fingerprint") == p["fingerprint"]:
            continue
        with np.load(views[(p["person"], p["master"])]) as zm, np.load(views[slave_view_key(p)]) as zs:
            vm, vs = {k: zm[k] for k in zm.files}, {k: zs[k] for k in zs.files}
        common, im, is_ = np.intersect1d(vm["frame_ids"], vs["frame_ids"], return_indices=True)
        vm = {k: (a[im] if k in ("logits", "pose", "root", "cam_trans", "box") else a) for k, a in vm.items()}
        vs = {k: (a[is_] if k in ("logits", "pose") else a) for k, a in vs.items()}
        pose, w = fuse_views(m, vm, vs)
        n = len(common)
        root = full_camera_root(vm["root"], vm["box"], vm["K"])
        joints, face, transl = body_points(torch, layer, pose, root, vm["cam_trans"], vm["box"], vm["K"],
                                           Rt, Ft, device="cuda")
        mm, ms = json.loads(str(vm["meta"])), json.loads(str(vs["meta"]))
        meta = {"revision": job["pair_revision"], "fingerprint": p["fingerprint"], "model": m["tag"],
                "sequence": job["sequence"], "person": p["person"], "master": p["master"], "slave": p["slave"],
                "frames": int(n), "betas_expression": 0.5, "own_box_frames": [mm.get("own_box_frames"), ms.get("own_box_frames")],
                "view_fingerprints": [mm.get("fingerprint"), ms.get("fingerprint")],
                "mean_master_weight": float(w[0].mean()) if n else None}
        if "slave_tracks" in p:
            meta.update(association=job.get("association"), slave_view=p["slave_view"], slave_tracks=p["slave_tracks"])
        save_npz(p["out"], frame_ids=common.astype(np.int64), joints=joints.astype(np.float32),
                 joint_names=np.array(names), face=face.astype(np.float32), face_names=np.array(face_names),
                 pose=pose.astype(np.float32), root=root.astype(np.float32), transl=transl.astype(np.float32),
                 master_weight=w[0].astype(np.float32), meta=np.array(json.dumps(meta)))
        n_done += 1
        if n_done % 50 == 0 or i == len(job["pairs"]) - 1:
            log(f"  pairs: {i + 1}/{len(job['pairs'])}")
    return n_done


# ----------------------------------------------------------------------------- self-test
def selftest(m, job, n_frames):
    """Split pipeline vs original Fusion_Net.forward on n_frames of the first pair."""
    import cv2
    torch = m["torch"]
    try:
        import trimesh  # noqa: F401
    except ImportError:
        log("selftest skipped: trimesh is not installed (Fusion_Net imports it): pip install trimesh")
        return None
    from common.pose_nets.fuse import Fusion_Net
    p = job["pairs"][0] if job["pairs"] else None
    if p is None:
        log("selftest skipped: no pair in this job")
        return None
    vmap = {(v["person"], v["camera"]): v for v in job["views"]}
    vm, vs = vmap[(p["person"], p["master"])], vmap[slave_view_key(p)]
    common = sorted(set(vm["frame_ids"]) & set(vs["frame_ids"]))
    pick = [common[int(i)] for i in np.linspace(0, len(common) - 1, n_frames)]
    crops, d_crop = {}, 0.0
    for v in (vm, vs):
        if not v.get("video"):
            log("selftest skipped: the job has no video for this pair (its views were already computed)")
            return None
        cap = cv2.VideoCapture(v["video"])
        rows = {f: r for r, f in enumerate(v["frame_ids"])}
        sc = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / v["image_size"][0]
        for f in pick:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"selftest: cannot read frame {f} of {v['video']}")
            box = np.asarray(v["boxes"][rows[f]], float) * sc
            crops[(v["camera"], f)] = crop_reference(frame, box)
            d_crop = max(d_crop, float(np.abs(crop(frame, box) - crops[(v["camera"], f)]).max()))
        cap.release()
    net = Fusion_Net(m["encoder"], m["cfg"].dataset)
    net.load_state_dict(m["fusion_sd"])
    net = net.cuda().eval()
    zeros = torch.zeros((len(pick), m["smpl_x"].pos_joint_num, 3)).float().cuda()
    inputs = {str(i): {"img": torch.from_numpy(np.stack([crops[(v["camera"], f)] for f in pick])).float().cuda()}
              for i, v in enumerate((vm, vs))}
    with torch.no_grad():
        out = net(inputs, {"0": {"joint_img": zeros}, "1": {"joint_img": zeros}}, {"0": {}, "1": {}}, "test")
    a = encode(m, [crops[(vm["camera"], f)] for f in pick])
    b = encode(m, [crops[(vs["camera"], f)] for f in pick])
    mine, _ = fuse_views(m, a, b)
    ref = out["smplx_pose"].float().cpu().numpy()
    root = out["smplx_root"][0].float().cpu().numpy()   # fuse.py permutes the stacked roots to (V, B, 3); 0 = master
    if mine.shape != ref.shape or a["root"].shape != root.shape:
        raise RuntimeError(f"selftest: shapes differ: split pose {mine.shape} vs Fusion_Net {ref.shape}, "
                           f"master root {a['root'].shape} vs {root.shape}")
    d_pose = float(np.abs(mine - ref).max())
    d_root = float(np.abs(a["root"] - root).max())
    d_shape = float(np.abs(out["smplx_shape"].cpu().numpy() - 0.5).max())
    d_expr = float(np.abs(out["smplx_expr"].cpu().numpy() - 0.5).max())
    log(f"selftest {p['person']} {p['master']}->{p['slave']}, frames {pick}:")
    log(f"  fused pose max |split - Fusion_Net| = {d_pose:.2e} rad; master root {d_root:.2e}; "
        f"Fusion_Net shape - 0.5 = {d_shape:.2e}, expression - 0.5 = {d_expr:.2e}")
    log(f"  window crop vs MUC full-frame crop: max |diff| = {d_crop:.2e} (pixel values / 255)")
    stored = Path(vm["out"])
    if stored.is_file():
        with np.load(stored) as z:
            rows = [list(z["frame_ids"]).index(f) for f in pick]
            d_view = float(np.abs(z["logits"][rows] - a["logits"]).max())
        log(f"  stored view logits vs fresh crop (sequential decode vs seek): {d_view:.2e}")
    ok = d_pose < 1e-4 and d_root < 1e-5 and d_shape < 1e-5 and d_expr < 1e-5 and d_crop < 1e-2
    log("  selftest " + ("PASSED" if ok else "FAILED"))
    return ok


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--job", nargs="*", default=[], help="job.json file(s) from muc_baseline/jobs.py")
    ap.add_argument("--muc-root", required=True, help="MUC_BK checkout (with its weights and human_model_files)")
    ap.add_argument("--fusion-ckpt", help="MUC checkpoint (default: rich.pt / human36m*.pt found under --muc-root)")
    ap.add_argument("--deftrafo", help=f"{DEFTRAFO} (default: under --muc-root/{HMF}/smplx)")
    ap.add_argument("--batch", type=int, default=32, help="crops per encoder batch")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--selftest", type=int, default=0, metavar="N", help="check the split on N frames of the first pair")
    ap.add_argument("--check", action="store_true", help="only check the env and files (no GPU work, no job needed)")
    ap.add_argument("--ckpt", default="rich", choices=["rich", "human36m"], help="for --check without --job")
    a = ap.parse_args()
    a.muc_root = str(Path(a.muc_root).resolve())   # setup_muc changes into MUC_BK
    a.fusion_ckpt = str(Path(a.fusion_ckpt).resolve()) if a.fusion_ckpt else None
    a.deftrafo = str(Path(a.deftrafo).resolve()) if a.deftrafo else None
    if not a.job and not a.check:
        ap.error("--job is required (unless --check)")
    jobs = [json.loads(Path(j).read_text(encoding="utf-8")) for j in a.job]
    ckpts = sorted({j["ckpt"] for j in jobs}) or [a.ckpt]
    if len(ckpts) != 1:
        raise SystemExit(f"jobs use different checkpoints {ckpts}: run them separately")
    problems = preflight(a, ckpts[0])
    if problems:
        print("[muc] NOT READY:\n  " + "\n  ".join(problems), flush=True)
        sys.exit(2)
    if a.check:
        missing = [m for m in ("torch", "cv2", "scipy", "mmcv", "mmpose", "smplx", "chumpy", "plyfile")
                   if __import__("importlib").util.find_spec(m) is None]
        if missing:
            print(f"[muc] NOT READY: python packages missing in {sys.executable}: {missing}", flush=True)
            sys.exit(2)
        log("checks passed (files, numpy<2, packages; GPU is checked when the model loads)")
        return
    sys.path.append(str(REPO))   # muc_baseline.shared; after MUC so MUC's own 'common' wins
    m = setup_muc(a, ckpts[0])
    for note in NOTES:
        log(f"note: {note}")
    R, F, dpath = load_smpl_maps(a.muc_root, jobs[0]["regressor"], a.deftrafo)
    log(f"SMPL-X -> SMPL: {dpath}")
    t_all = time.time()
    failed = False
    for jp, job in zip(a.job, jobs):
        log(f"== {job['sequence']}: {sum(v.get('todo', False) for v in job['views'])} view(s), "
            f"{len(job['pairs'])} pair(s)")
        t0 = time.time()
        nv = run_views(m, job, a.batch)
        npairs = run_pairs(m, job, R, F)
        log(f"   {job['sequence']}: {nv} view(s), {npairs} pair file(s) in {(time.time() - t0) / 60:.1f} min")
        if a.selftest:
            failed |= selftest(m, job, a.selftest) is False
    log(f"done in {(time.time() - t_all) / 60:.1f} min")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
