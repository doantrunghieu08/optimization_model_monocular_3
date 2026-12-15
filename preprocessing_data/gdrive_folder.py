"""Public Google Drive FOLDERS of the GVHMR configs: GT poses3d/ and colmap/.

gdown.download_folder lists at most 50 files, a GT folder holds hundreds of frames, so the
folder is listed through Drive's embedded folder view (no login, "anyone with the link").
"""
import html
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LIST_URL = "https://drive.google.com/embeddedfolderview"
DRIVE_API = "https://www.googleapis.com/drive/v3/files"
ENTRY = re.compile(r'class="flip-entry" id="entry-([\w-]+)".*?href="([^"]+)".*?class="flip-entry-title">(.*?)</div>', re.S)
# images.txt + scale.npy are what EXT=1 reads; cameras.txt is kept for reference.
COLMAP_FILES = ("images.txt", "scale.npy", "cameras.txt")
COLMAP_REQUIRED = ("images.txt", "scale.npy")


def oauth_token():
    # ponytail: optional OAuth Bearer token (Colab refreshes GDRIVE_TOKEN_FILE) bypasses gdown public-link blocks
    tf = os.environ.get("GDRIVE_TOKEN_FILE", "").strip()
    if tf:
        p = Path(tf)
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return os.environ.get("GDRIVE_OAUTH_TOKEN", "").strip() or None


def oauth_download(file_id, *, dst_path=None, dest_dir=None):
    """Download a Drive file via API v3 using oauth_token(); return Path or None if no token."""
    if not oauth_token():
        return None
    import requests

    if dst_path is None:
        if dest_dir is None:
            raise ValueError("Specify dst_path or dest_dir")
        dest_dir = Path(dest_dir).resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        meta = None
        for i in range(4):
            r = requests.get(
                f"{DRIVE_API}/{file_id}",
                params={"fields": "name", "supportsAllDrives": "true"},
                headers={"Authorization": f"Bearer {oauth_token()}"},
                timeout=(15, 30),
            )
            if r.status_code == 200:
                meta = r.json()
                break
            if r.status_code not in (401, 403, 429, 500, 502, 503, 504) or i == 3:
                raise RuntimeError(f"Drive API metadata failed for {file_id}: HTTP {r.status_code}")
            time.sleep(2 ** (i + 1))
        name = Path(meta.get("name") or f"{file_id}.bin").name
        dst_path = (dest_dir / name).resolve()
        if dest_dir not in dst_path.parents:
            raise RuntimeError(f"Drive file name leaves destination: {name}")
    else:
        dst_path = Path(dst_path)
        dst_path.parent.mkdir(parents=True, exist_ok=True)

    if dst_path.is_file() and dst_path.stat().st_size > 0:
        return dst_path
    tmp = dst_path.with_suffix(dst_path.suffix + ".oauth-part")
    for i in range(4):
        try:
            with requests.get(
                f"{DRIVE_API}/{file_id}",
                params={"alt": "media", "supportsAllDrives": "true"},
                headers={"Authorization": f"Bearer {oauth_token()}"},
                stream=True, timeout=(15, 60),
            ) as r:
                if r.status_code in (401, 403, 429, 500, 502, 503, 504) and i < 3:
                    time.sleep(2 ** (i + 1))
                    continue
                if r.status_code != 200:
                    raise RuntimeError(f"Drive API download failed for {file_id}: HTTP {r.status_code}")
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if tmp.is_file() and tmp.stat().st_size > 0:
                tmp.replace(dst_path)
                return dst_path
        except Exception:
            tmp.unlink(missing_ok=True)
            if i == 3:
                raise
            time.sleep(2 ** (i + 1))
    raise RuntimeError(f"Drive API download empty for {file_id}")


def list_folder(folder_id):
    """[(file id, name, is_folder)] of a Drive folder (OAuth API v3 when token present, else public view)."""
    import requests

    tok = oauth_token()
    if tok:
        out, page_token = [], None
        while True:
            params = {
                "q": f"'{folder_id}' in parents and trashed=false",
                "fields": "nextPageToken,files(id,name,mimeType)",
                "pageSize": 1000,
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token
            r = requests.get(DRIVE_API, params=params, headers={"Authorization": f"Bearer {oauth_token()}"}, timeout=(15, 60))
            if r.status_code != 200:
                break
            data = r.json()
            for it in data.get("files", []):
                out.append((it["id"], it["name"], it.get("mimeType") == "application/vnd.google-apps.folder"))
            page_token = data.get("nextPageToken")
            if not page_token:
                return out

    for attempt in range(4):
        response = requests.get(LIST_URL, params={"id": folder_id}, timeout=(15, 60))
        if response.status_code == 200:
            entries = [(fid, html.unescape(name), "/folders/" in href) for fid, href, name in ENTRY.findall(response.text)]
            if entries or attempt == 3:
                return entries
        if attempt < 3:
            time.sleep(5 * (attempt + 1))
    return []


def _download_all(jobs, workers=8):
    from run_drive_benchmark import download  # reuses finished files, keeps partial ones apart

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(download, fid, path) for fid, path in jobs]:
            future.result()


def fetch_gt_folder(entries, poses_dir):
    """Download every <frame>.npy of a listed GT folder (or of its poses3d/ subfolder)."""
    frames = [(fid, name) for fid, name, is_folder in entries
              if not is_folder and re.fullmatch(r"\d+\.npy", name)]
    if not frames:
        sub = next((fid for fid, name, is_folder in entries if is_folder and name == "poses3d"), None)
        if sub is None:
            raise ValueError("GT Drive folder holds no <frame>.npy and no poses3d/ subfolder")
        return fetch_gt_folder(list_folder(sub), poses_dir)
    # ponytail: Drive folders occasionally contain duplicate uploads of the same frame; deduplicate cleanly
    dedup = {}
    for fid, name in frames:
        dedup.setdefault(int(name[:-4]), (fid, name))
    if len(dedup) < len(frames):
        print(f"[gt] WARNING: skipped {len(frames) - len(dedup)} duplicate frame file(s) in GT Drive folder")
    frames = [dedup[n] for n in sorted(dedup)]
    numbers = sorted(dedup)
    gaps = numbers[-1] - numbers[0] + 1 - len(numbers)
    if gaps:
        print(f"[gt] WARNING: {gaps} frame number(s) missing between {numbers[0]} and {numbers[-1]}; "
              "check that the Drive listing is complete")
    poses_dir = Path(poses_dir)
    poses_dir.mkdir(parents=True, exist_ok=True)
    print(f"[gt] downloading {len(frames)} frames ({numbers[0]}..{numbers[-1]})")
    _download_all([(fid, poses_dir / name) for fid, name in frames])
    return poses_dir


def fetch_colmap(folder_id, seq_dir):
    """<seq_dir>/colmap/workplace/{images.txt, scale.npy, cameras.txt}, where EXT=1 looks."""
    wp = Path(seq_dir) / "colmap" / "workplace"
    if all((wp / name).is_file() and (wp / name).stat().st_size for name in COLMAP_REQUIRED):
        print(f"[cache] COLMAP: reuse {wp}")
        return wp
    entries = list_folder(folder_id)
    sub = next((fid for fid, name, is_folder in entries if is_folder and name.lower() == "workplace"), None)
    if sub is not None:
        entries = list_folder(sub)
    found = {name: fid for fid, name, is_folder in entries if not is_folder and name in COLMAP_FILES}
    missing = [name for name in COLMAP_REQUIRED if name not in found]
    if missing:  # without scale.npy the evaluator would silently assume COLMAP world == GT world
        raise ValueError(f"COLMAP Drive folder lacks {missing}")
    _download_all([(fid, wp / name) for name, fid in found.items()])
    return wp
