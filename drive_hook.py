"""Tải một thư mục kết quả lên Google Drive qua web app Apps Script (cùng web app với wham_sheet.py).

Tệp hook có hai dòng url=<link /exec> và key=<khoá>; giữ kín, không commit. File thuộc tài khoản đã Deploy web app, nằm
trong một thư mục con (tên name) của thư mục đích: parent (ID hoặc link), không có thì thư mục gốc OUTPUT_FOLDER_ID của
web app. Đã có thư mục cùng tên thì dùng lại; file cùng tên cùng dung lượng thì không gửi lại, khác dung lượng thì thay
(bản cũ vào thùng rác). Web app chỉ nhận parent khi đã có đoạn DEST trong Code.gs (docs/extra_metrics.md).
"""
import json
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RETRIES = 3   # mỗi file; lỗi do web app báo (sai key, không có quyền) thì không thử lại
MIME = {".csv": "text/csv", ".zip": "application/zip", ".txt": "text/plain", ".log": "text/plain", ".json": "application/json"}


class HookError(RuntimeError):
    """Lỗi do chính web app báo (key sai, không mở được thư mục, ...): thử lại không khắc phục được."""


class OldWebApp(HookError):
    """Web app chưa có op "done"."""


def _detail(exc):
    try:
        return re.sub(r"\s+", " ", exc.read().decode("utf-8", "replace"))[:200]
    except Exception:
        return str(exc)


def folder_id(text):
    """ID thư mục từ một ID hoặc link https://drive.google.com/drive/folders/<ID>?..."""
    m = re.search(r"/folders/([\w-]+)", text) or re.search(r"[?&]id=([\w-]+)", text)
    fid = m.group(1) if m else text.strip()
    if not re.fullmatch(r"[\w-]{20,}", fid):
        raise SystemExit(f"{text!r} không phải ID hoặc link thư mục Google Drive")
    return fid


class DriveHook:
    def __init__(self, path, parent=None):
        self.parent = folder_id(parent) if parent else ""
        if not Path(path).is_file():
            raise SystemExit(f"{path}: không thấy tệp hook")
        cfg = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
        self.url, self.key = cfg.get("url", ""), cfg.get("key", "")
        self._folders = {}
        if not self.url.startswith(("https://", "http://")) or not self.key:
            raise SystemExit(f"{path}: cần dòng url= (link /exec của web app) và key=")

    def call(self, op, **kw):
        if self.parent:
            kw["parent_id"] = self.parent
        body = json.dumps({**kw, "op": op, "key": self.key, "gid": ""}).encode()
        req = Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=120) as r:   # Apps Script trả 302 sang trang kết quả; urllib tự theo
                text = r.read().decode("utf-8", "replace")
        except HTTPError as e:
            raise RuntimeError(f"web app trả HTTP {e.code} ({_detail(e)})")
        try:
            res = json.loads(text)
        except ValueError:
            raise RuntimeError("web app không trả JSON (Who has access đã là Anyone chưa?): "
                               + re.sub(r"\s+", " ", text)[:200])
        if not res.get("ok"):
            raise HookError(f"web app báo lỗi: {res.get('error')}")
        return res

    def check(self):
        """Hỏi web app sẽ ghi vào đâu, chưa tạo gì: sai key, không mở được thư mục đích, hoặc web app bản cũ (bỏ qua
        parent, ghi vào thư mục gốc của nó) thì dừng ở đây. Trả về "tên + link" của thư mục đích."""
        for i in range(RETRIES):
            try:
                where = str(self.call("ping").get("output_folder", ""))
                break
            except HookError as e:
                raise SystemExit(str(e))
            except (URLError, OSError, RuntimeError) as e:
                if i == RETRIES - 1:
                    raise SystemExit(f"không gọi được web app: {e}")
                time.sleep(5 * (i + 1))
        if where.startswith("LỖI"):
            raise SystemExit(f"web app không mở được thư mục đích {self.parent}: {where}. Kiểm tra ID, và chia sẻ thư mục "
                             "đó với quyền Editor cho tài khoản đã Deploy web app.")
        if self.parent and self.parent not in where:
            raise SystemExit(f"web app đang chạy bản cũ: nó bỏ qua thư mục đích {self.parent} và sẽ ghi vào {where}. Thêm "
                             "3 dòng DEST vào Apps Script rồi Deploy phiên bản mới (docs/extra_metrics.md).")
        return where

    def folder(self, name):
        """(ID, link) của thư mục con tên name trong thư mục đích, tạo nếu chưa có."""
        name = re.sub(r"[^\w.-]+", "_", name)
        if name not in self._folders:
            res = self.call("folder", name=name)
            self._folders[name] = res["folder_id"], res.get("url", "")
        return self._folders[name]

    def done(self, sequence, add=None):
        """Sổ các cặp camera đã chạy của một sequence, tệp _done_<sequence>.jsonl trong thư mục đích: danh sách dict,
        một dict mỗi dòng. add: ghi thêm một dòng. Dòng của thư mục kết quả đã xoá thì web app không trả về."""
        kw = {"name": sequence}
        if add is not None:
            kw["add"] = json.dumps(add, separators=(",", ":"))
        for i in range(RETRIES):
            try:
                lines = self.call("done", **kw).get("lines", [])
                break
            except (URLError, OSError, RuntimeError) as e:   # cả HookError: khoá bận, Drive quá tải
                if "op không hỗ trợ" in str(e):
                    raise OldWebApp("web app đang chạy bản cũ, chưa có sổ các cặp đã chạy (op done). Thêm đoạn trong "
                                    "docs/extra_metrics.md vào Apps Script rồi Deploy phiên bản mới.")
                if i == RETRIES - 1:
                    raise RuntimeError(f"không đọc/ghi được sổ cặp đã chạy của {sequence}: {e}")
                time.sleep(5 * (i + 1))
        return [json.loads(ln) for ln in lines]

    def upload(self, path, folder_id):
        """Gửi một file (thay bản cũ cùng tên nếu khác dung lượng). Trả về file ID trên Drive."""
        path = Path(path)
        size = path.stat().st_size
        mime = MIME.get(path.suffix, "application/octet-stream")
        for i in range(RETRIES):
            try:
                s = self.call("session", folder_id=folder_id, name=path.name, size=size, mime=mime, replace=True)
                if s.get("exists") and not s.get("conflict"):
                    return s["file_id"]
                with open(path, "rb") as f:
                    req = Request(s["upload_url"], data=f, method="PUT",
                                  headers={"Content-Type": mime, "Content-Length": str(size)})
                    with urlopen(req, timeout=600) as r:
                        return json.loads(r.read().decode("utf-8"))["id"]
            except HookError:
                raise
            except (HTTPError, URLError, OSError, RuntimeError, ValueError, KeyError) as e:
                msg = f"HTTP {e.code} {_detail(e)}" if isinstance(e, HTTPError) else f"{type(e).__name__}: {e}"
                if i == RETRIES - 1:
                    raise RuntimeError(f"không tải được {path.name} lên Drive: {msg}")
                time.sleep(5 * (i + 1))


def upload_dir(hook, local_dir, name, keep=False, log=print):
    """Gửi mọi file (không ẩn) của local_dir vào thư mục name trên Drive; file đã lên thì xoá khỏi máy ngay (trừ
    keep), thư mục trống thì xoá luôn. Lỗi giữa chừng: các file chưa gửi vẫn còn, chạy lại là gửi tiếp."""
    local_dir = Path(local_dir)
    files = sorted(p for p in local_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        raise SystemExit(f"{local_dir}: không có file nào để tải lên")
    folder_id, url = hook.folder(name)
    where = url or f"thư mục {folder_id}"
    log(f"Drive: gửi {len(files)} file ({sum(p.stat().st_size for p in files) / 1e6:.1f} MB) vào {where}")
    for i, p in enumerate(files, 1):
        hook.upload(p, folder_id)
        if not keep:
            p.unlink()
        log(f"Drive: {i}/{len(files)} {p.name}")
    if not keep and not any(local_dir.iterdir()):
        local_dir.rmdir()
    log(f"Drive: xong {len(files)} file -> {where}" + ("" if keep else f"; đã xoá {local_dir} trên máy"))
    return where
