"""Tệp segments gộp nhiều sequence (vd harmony4d_segments.yml, xuất từ sheet GVHMR_All) -> configs/<seq>.yml.

Tệp gộp có cùng dạng với configs/<seq>.yml (segments: name, target_person, ground_truth_dir, ground_truth_dir_2d,
colmap_dir, cameras[id, pkl, tracking_result, keypoints_2d, image_size, ...]) nhưng chứa nhiều sequence. Sequence
= tên segment bỏ đuôi _<target_person> (013_grappling2_aria01 -> 013_grappling2), như label_persons.

Mỗi sequence được chọn:
  * chưa có configs/<seq>.yml -> ghi mới (camera dùng chung qua anchor &cams_<seq>, như label_persons);
  * đã có và cùng dữ liệu (mọi Drive ID trong tệp gộp có cùng giá trị trong config; khoá *_local, video, ...
    chỉ có ở config thì không tính) -> dùng config có sẵn, giữ *_local nên không tải lại;
  * đã có nhưng KHÁC (vd Drive ID của pkl, GT, COLMAP) -> KHÔNG ghi đè (config do người dùng sửa tay), in khác
    biệt; replace=True (run_gvhmr_pipeline.py --segments-replace) thì cất bản cũ thành <config>.bak-<giờ> rồi ghi.
Người thiếu (vd config chỉ có aria01) không tính là khác: label_persons --persons tự thêm segment.

  venv311/bin/python -m preprocessing_data.segments ~/Downloads/harmony4d_segments.yml            # liệt kê + so
  venv311/bin/python -m preprocessing_data.segments ~/Downloads/harmony4d_segments.yml --seq '0*_grappling2' --write
"""
import argparse
import copy
import datetime
import fnmatch
import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEQ_FIELDS = ("ground_truth_dir", "ground_truth_dir_2d", "colmap_dir")
IGNORED = ("name", "target_person", "added_by", "cameras")   # không phải dữ liệu (nhãn segment)


def sequence_name(segment):
    """'013_grappling2_aria01' -> '013_grappling2' (giống label_persons._sequence_name)."""
    name = str(segment.get("name") or "sequence")
    suffix = f"_{segment.get('target_person', '')}"
    if name.endswith(suffix) and len(name) > len(suffix):
        name = name[:-len(suffix)]
    return re.sub(r"[^\w.-]+", "_", name)


def load_segments(path):
    """(OrderedDict {seq: [segment]}, [dòng chú thích đầu tệp]). Các segment của một sequence phải cùng GT."""
    text = Path(path).expanduser().read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    segs = data.get("segments") or []
    if not segs:
        raise ValueError(f"{path}: không có segments")
    out = OrderedDict()
    for i, s in enumerate(segs):
        if not isinstance(s, dict) or not s.get("name") or not s.get("cameras"):
            raise ValueError(f"{path}: segments[{i}] thiếu name hoặc cameras")
        out.setdefault(sequence_name(s), []).append(s)
    for seq, ss in out.items():
        gts = {str(s.get("ground_truth_dir")) for s in ss}
        if len(gts) > 1:
            raise ValueError(f"{path}: sequence {seq} có các segment khác ground_truth_dir: {sorted(gts)}")
    header = [ln for ln in text.splitlines()[:10] if ln.startswith("#")]
    return out, header


def select(names, patterns):
    """(tên được chọn theo thứ tự trong tệp, [mẫu không khớp tên nào]). Mẫu kiểu shell: '0*_grappling2'."""
    if not patterns:
        return list(names), []
    chosen, unmatched = [], []
    for p in patterns:
        hit = [n for n in names if fnmatch.fnmatchcase(n, p)]
        if not hit:
            unmatched.append(p)
        chosen += hit
    return list(dict.fromkeys(chosen)), unmatched


def _strip(entry):
    return {k: copy.deepcopy(v) for k, v in entry.items() if not str(k).endswith("_local")}


def identity(segments):
    """Dữ liệu của một sequence (không nhãn, không *_local): {field: [giá trị], cameras: {id: {khoá: giá trị}}}."""
    out = {f: sorted({str(s[f]) for s in segments if s.get(f) is not None}) for f in SEQ_FIELDS}
    extra = sorted({k for s in segments for k in s if k not in IGNORED and k not in SEQ_FIELDS
                    and not str(k).endswith("_local")})
    for k in extra:
        out[k] = sorted({json.dumps(s[k], sort_keys=True, default=str) for s in segments if k in s})
    cams = {}
    for s in segments:
        for c in s.get("cameras") or []:
            cams.setdefault(str(c.get("id")), _strip(c))
    out["cameras"] = cams
    return out


def data_sha(segments):
    """Dấu vân tay dữ liệu (Drive ID, image_size, ...) để không resume lẫn hai bộ dữ liệu trong một thư mục kết quả."""
    return hashlib.sha1(json.dumps(identity(segments), sort_keys=True, default=str).encode()).hexdigest()[:12]


def persons(segments):
    return sorted({str(s.get("target_person")) for s in segments if s.get("target_person")})


def diff(existing, new):
    """[khác biệt] giữa config có sẵn và tệp gộp (rỗng = cùng dữ liệu). Khoá chỉ có ở config có sẵn được bỏ qua."""
    a, b = identity(existing), identity(new)
    out = []
    for f in [k for k in b if k != "cameras"]:
        if b[f] and a.get(f) != b[f]:
            out.append(f"{f}: {', '.join(a.get(f) or ['(không có)'])} -> {', '.join(b[f])}")
    ca, cb = a["cameras"], b["cameras"]
    if set(cb) - set(ca):
        out.append(f"camera chỉ có trong tệp gộp: {', '.join(sorted(set(cb) - set(ca)))}")
    if set(ca) - set(cb):
        out.append(f"camera chỉ có trong config: {', '.join(sorted(set(ca) - set(cb)))}")
    for cid in sorted(set(ca) & set(cb)):
        for k, v in cb[cid].items():
            if ca[cid].get(k) != v:
                old = json.dumps(ca[cid].get(k), default=str) if k in ca[cid] else "(không có)"
                out.append(f"{cid}.{k}: {old} -> {json.dumps(v, default=str)}")
    return out


def _block(obj, indent):
    text = yaml.safe_dump(obj, sort_keys=False, default_flow_style=False, allow_unicode=True, width=1000)
    return [" " * indent + ln for ln in text.rstrip("\n").splitlines()]


def render(seq, segments, source, header=()):
    """Văn bản YAML của configs/<seq>.yml: các segment dùng chung danh sách camera thì dùng anchor &cams_<seq>
    (đúng kiểu label_persons ghi), khối thường (label_persons chèn được *_local dưới từng giá trị)."""
    lines = [f"# Tạo bởi run_gvhmr_pipeline.py --segments từ {Path(source).name} (sequence {seq}), "
             f"{datetime.datetime.now():%Y-%m-%d %H:%M}"] + [ln for ln in header if ln.startswith("#")]
    lines.append("segments:")
    anchor = f"cams_{re.sub(r'[^0-9A-Za-z_]', '_', seq)}"
    first_cams = None
    for s in segments:
        head = {k: v for k, v in s.items() if k != "cameras"}
        body = _block(head, 0) if head else []
        lines.append("- " + body[0])
        lines += ["  " + ln for ln in body[1:]]
        cams = s["cameras"]
        if first_cams is None:
            first_cams = cams
            lines.append(f"  cameras: &{anchor}")
            lines += _block(cams, 2)
        elif cams == first_cams:
            lines.append(f"  cameras: *{anchor}")
        else:
            lines.append("  cameras:")
            lines += _block(cams, 2)
    text = "\n".join(lines) + "\n"
    got = yaml.safe_load(text)["segments"]
    if json.dumps(got, sort_keys=True, default=str) != json.dumps(segments, sort_keys=True, default=str):
        raise RuntimeError(f"{seq}: YAML ghi ra đọc lại không khớp tệp gộp; không ghi")
    return text


def materialize(path, patterns=None, configs_dir="configs", replace=False, write=True, log=print):
    """Tách tệp gộp thành <configs_dir>/<seq>.yml cho các sequence khớp patterns.
    -> ([(seq, đường dẫn config, trạng thái, [khác biệt])], [mẫu không khớp]).
    Trạng thái: new (vừa ghi / sẽ ghi), same (dùng config có sẵn), differs (khác, không ghi đè), replaced."""
    groups, header = load_segments(path)
    names, unmatched = select(list(groups), patterns)
    cdir = Path(configs_dir)
    cdir = cdir if cdir.is_absolute() else ROOT / cdir
    out = []
    for seq in names:
        segs = groups[seq]
        cfg = cdir / f"{seq}.yml"
        if not cfg.is_file():
            if write:
                cfg.parent.mkdir(parents=True, exist_ok=True)
                cfg.write_text(render(seq, segs, path, header), encoding="utf-8")
            out.append((seq, cfg, "new", []))
            continue
        old = (yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}).get("segments") or []
        d = diff(old, segs)
        if not d:
            miss = sorted(set(persons(segs)) - set(persons(old)))
            out.append((seq, cfg, "same", [f"người chưa có segment trong config (label_persons sẽ thêm): "
                                           f"{', '.join(miss)}"] if miss else []))
        elif replace:
            if write:
                bak = cfg.with_name(f"{cfg.name}.bak-{datetime.datetime.now():%Y%m%d-%H%M%S}")
                cfg.rename(bak)
                cfg.write_text(render(seq, segs, path, header), encoding="utf-8")
                d = [f"bản cũ cất ở {bak.name}"] + d
            out.append((seq, cfg, "replaced", d))
        else:
            out.append((seq, cfg, "differs", d))
    return out, unmatched


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("segments", help="tệp segments gộp (vd harmony4d_segments.yml)")
    ap.add_argument("--seq", nargs="+", help="mẫu tên sequence (mặc định: mọi sequence trong tệp)")
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--write", action="store_true", help="ghi config cho sequence chưa có (mặc định chỉ liệt kê)")
    ap.add_argument("--replace", action="store_true", help="ghi đè config KHÁC tệp gộp (bản cũ -> .bak-<giờ>)")
    a = ap.parse_args()
    res, unmatched = materialize(a.segments, a.seq, a.configs_dir, a.replace, write=a.write)
    for seq, cfg, st, d in res:
        print(f"{seq:24s} {st:9s} {cfg.relative_to(ROOT) if ROOT in cfg.parents else cfg}")
        for x in d[:12]:
            print(f"    {x}")
        if len(d) > 12:
            print(f"    ... và {len(d) - 12} khác biệt nữa")
    for p in unmatched:
        print(f"mẫu {p!r}: không khớp sequence nào trong tệp")
    if not a.write and any(st == "new" for _, _, st, _ in res):
        print("(chưa ghi gì: thêm --write)")


if __name__ == "__main__":
    main()
