import json
from pathlib import Path
import numpy as np


def json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError("Object of type {} is not JSON serializable".format(type(obj).__name__))


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data, indent=None, ensure_parent=True):
    path = Path(path)
    if ensure_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    # ponytail: single C-level json.dumps + compact default avoids 3-4x Python indent stream overhead
    path.write_text(json.dumps(data, indent=indent, ensure_ascii=False, default=json_default), encoding="utf-8")
