"""Self-test for the live demo logic:  .venv\\Scripts\\python.exe -X utf8 -m modal_app.test_live"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from modal_app import live

HERE = os.path.dirname(os.path.abspath(__file__))


def collect(d, pool, **kw):
    t0, out, stamps = time.perf_counter(), [], []
    for ev, p in live.vote_events(d["X"], d["y"], d["names"], pool=pool, **kw):
        out.append((ev, p)); stamps.append((ev, round(time.perf_counter() - t0, 1)))
    return out, stamps


if __name__ == "__main__":
    d = np.load(os.path.join(HERE, "build", "nslkdd.npz"))
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for rt in (True, False):
            kw = dict(k=12, runs=6, stratify=True, random_ties=rt, seed=7)
            a, stamps = collect(d, pool, **kw)
            names = [e for e, _ in a]
            assert names == ["start"] + ["run"] * 6 + ["done", "score"], names
            done, score = a[-2][1], a[-1][1]
            n = len(done["selected"])
            assert (n == 12) if not rt else (1 <= n <= 12), n
            assert score["n_kept"] == n and score["n_all"] == 41
            assert all(0 <= score[c][w] <= 1 for c in ("dt", "knn") for w in ("kept", "all")), score
            b, _ = collect(d, pool, **kw)                       # same seed -> same vote and same scores
            assert b[-2][1]["selected"] == done["selected"] and b[-1][1] == score
            print(f"random_ties={rt}: kept {n} {[done['names'][i] for i in done['selected']]}")
            print(f"   agreement {done['jaccard']}, score {score}")
            print(f"   timing {stamps}")

    try:
        live.parse({"dataset": "nslkdd", "k": "99"}); raise SystemExit("k=99 accepted")
    except ValueError:
        pass
    assert live.parse({"dataset": "cici2023", "random_ties": "0"})["random_ties"] is False
    print("live.py ACCEPTANCE: PASS")
