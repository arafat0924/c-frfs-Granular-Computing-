"""The live C-FRFS demo: one vote, streamed run by run, then a quick held-out accuracy check.

Shared by the Modal endpoint (modal_app/cfrfs_modal.py) and the local test server (webapp/server.py).

    for event, payload in vote_events(X, y, names, k=12, runs=10, stratify=True, random_ties=True, seed=0, pool=pool):
        ...   # ("start" | "run" | "done" | "score", dict)

How it differs from the 5-fold experiment: one stratified 80/20 split instead of 5 folds, the vote runs on the 80%
only, and every FRFS run gets its own random stream (SeedSequence.spawn) so the runs can go in parallel. The same seed
always gives the same result.
"""
from __future__ import annotations

from concurrent.futures import as_completed

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from src import cfrfs

N_BOOT = 300          # rows per FRFS run, as in the experiments
TEST_SIZE = 0.2
LIMITS = dict(k=(4, 20), runs=(3, 30), seed=(0, 1_000_000))


def _classifier(name):
    if name == "dt":
        return DecisionTreeClassifier(max_depth=12, random_state=0, class_weight="balanced")
    return KNeighborsClassifier(n_neighbors=5, n_jobs=1)


def warm(_=None):
    """Called once per worker at start-up so the first real run does not pay for the imports."""
    return 0


def one_run(Xs, ys, k, perm_seed):
    """One FRFS run on a sample (runs in a worker process). perm_seed None = file order, else random tie-breaking."""
    rng = np.random.default_rng(perm_seed) if perm_seed is not None else None
    return cfrfs.frfs_reduct(Xs, ys, k, rng)


def one_score(Xtr, ytr, Xte, yte, cols, clf):
    """Fit one classifier on the given columns, return macro-F1 on the held-out rows (runs in a worker process)."""
    m = _classifier(clf).fit(Xtr[:, cols], ytr)
    return float(f1_score(yte, m.predict(Xte[:, cols]), average="macro", zero_division=0))


def consensus(freq, k, random_ties):
    """Same rule as cfrfs.cfrfs(): keep freq >= 0.5; file order tops up to k; random ties keep the voted core only."""
    keep = freq >= 0.5
    if random_ties:
        if not keep.any():
            keep[np.argmax(freq)] = True
    elif keep.sum() < k:
        keep = np.zeros_like(keep)
        keep[np.argsort(-freq)[:k]] = True
    return keep


def vote_events(X, y, names, k, runs, stratify, random_ties, seed, pool):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    names = [str(n) for n in names]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)
    sc = MinMaxScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), np.clip(sc.transform(Xte), 0.0, 1.0)
    yield "start", {"names": list(names), "runs": runs, "n_train": len(ytr), "n_test": len(yte)}

    futures = []
    for child in np.random.SeedSequence(seed).spawn(runs):
        rng = np.random.default_rng(child)
        idx = cfrfs.sample_rows(ytr, N_BOOT, rng, stratify)
        perm_seed = int(rng.integers(2**63)) if random_ties else None
        futures.append(pool.submit(one_run, Xtr[idx], ytr[idx], k, perm_seed))

    freq = np.zeros(X.shape[1])
    masks = []
    for f in as_completed(futures):
        mask = f.result()
        masks.append(mask)
        freq += mask
        yield "run", {"i": len(masks), "runs": runs, "freq": np.round(freq / len(masks), 4).tolist()}
    freq /= runs

    keep = consensus(freq, k, random_ties)
    yield "done", {"selected": np.flatnonzero(keep).tolist(), "names": list(names), "freq": np.round(freq, 4).tolist(),
                   "jaccard": round(cfrfs.mean_jaccard(masks), 4), "random_ties": bool(random_ties)}

    kept, every = np.flatnonzero(keep), np.arange(X.shape[1])
    jobs = {(clf, which): pool.submit(one_score, Xtr, ytr, Xte, yte, cols, clf)
            for clf in ("dt", "knn") for which, cols in (("kept", kept), ("all", every))}
    score = {clf: {which: round(jobs[(clf, which)].result(), 4) for which in ("kept", "all")} for clf in ("dt", "knn")}
    yield "score", {**score, "n_kept": int(len(kept)), "n_all": int(X.shape[1]), "n_train": len(ytr), "n_test": len(yte)}


def parse(q):
    """Validate query parameters (dict of str -> str). Raises ValueError with a short message."""
    def num(name, default):
        try:
            v = int(q.get(name, default))
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a whole number")
        lo, hi = LIMITS[name]
        if not lo <= v <= hi:
            raise ValueError(f"{name} must be {lo}..{hi}")
        return v

    def flag(name, default):
        v = str(q.get(name, default))
        if v not in ("0", "1"):
            raise ValueError(f"{name} must be 0 or 1")
        return v == "1"

    dataset = q.get("dataset", "")
    if dataset not in ("nslkdd", "cici2023"):
        raise ValueError("unknown dataset")
    return dict(dataset=dataset, k=num("k", 12), runs=num("runs", 10), stratify=flag("stratify", 1),
                random_ties=flag("random_ties", 1), seed=num("seed", 0))
