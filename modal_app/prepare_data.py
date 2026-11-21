"""Turn a dataset into the small array file the live demo loads (same rows as the experiments: cap 20,000, seed 0).

    .venv\\Scripts\\python.exe -m modal_app.prepare_data nslkdd  -> modal_app/build/nslkdd.npz
    (CIC-IoT2023 is prepared on Modal itself: modal run modal_app/cfrfs_modal.py::prepare_cici)
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import cici, data  # noqa: E402


def save(path, X, y, names, class_names):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, X=X.astype(np.float64), y=y.astype(np.int64),
                        names=np.array(names), class_names=np.array(class_names))
    print(f"wrote {path}: X {X.shape}, classes {np.bincount(y).tolist()}")


def nslkdd(out_dir):
    X, y, names = data.load_nslkdd(os.path.join(ROOT, "data", "KDDTrain.txt"), cap=20000, seed=0)
    save(os.path.join(out_dir, "nslkdd.npz"), X, y, names, data.CLASS_NAMES)


def cici2023(sample_dir, out_dir):
    X, y, names = cici.load_cici2023(sample_dir, cap=20000, seed=0, labels="group")
    save(os.path.join(out_dir, "cici2023.npz"), X, y, names, cici.CLASS_NAMES_GROUP)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "nslkdd"
    if which != "nslkdd":
        sys.exit("only nslkdd is prepared locally; CIC-IoT2023 is prepared on Modal")
    nslkdd(os.path.join(ROOT, "modal_app", "build"))
