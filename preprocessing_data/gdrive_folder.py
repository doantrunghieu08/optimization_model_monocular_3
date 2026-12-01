"""Public Google Drive FOLDERS of the GVHMR configs: GT poses3d/ and colmap/.

gdown.download_folder lists at most 50 files, a GT folder holds hundreds of frames, so the
folder is listed through Drive's embedded folder view (no login, "anyone with the link").
"""
import html
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LIST_URL = "https://drive.google.com/embeddedfolderview"
ENTRY = re.compile(r'class="flip-entry" id="entry-([\w-]+)".*?href="([^"]+)".*?class="flip-entry-title">(.*?)</div>', re.S)
# images.txt + scale.npy are what EXT=1 reads; cameras.txt is kept for reference.
COLMAP_FILES = ("images.txt", "scale.npy", "cameras.txt")
COLMAP_REQUIRED = ("images.txt", "scale.npy")


def list_folder(folder_id):
    """[(file id, name, is_folder)] of a public folder; [] when the ID is not a listable folder."""
    import requests

    response = requests.get(LIST_URL, params={"id": folder_id}, timeout=(15, 60))
    if response.status_code != 200:
        return []
    return [(fid, html.unescape(name), "/folders/" in href) for fid, href, name in ENTRY.findall(response.text)]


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
    numbers = sorted(int(name[:-4]) for _, name in frames)
    if len(set(numbers)) != len(numbers):
        raise ValueError("GT Drive folder holds duplicate frame numbers")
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
