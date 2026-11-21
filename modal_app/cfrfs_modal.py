"""C-FRFS live demo on Modal (CPU only: FRFS and the classifiers are numpy/scikit-learn, a GPU would not help).

One-time setup, from the project root:
    modal volume create cfrfs-data
    modal volume put cfrfs-data modal_app/build/nslkdd.npz /nslkdd.npz     # made by: python -m modal_app.prepare_data nslkdd
    modal run --detach modal_app/cfrfs_modal.py::prepare_cici              # streams CIC-IoT2023 once, ~9 GB, writes /cici2023.npz
Deploy / update:
    modal deploy modal_app/cfrfs_modal.py

Endpoints (public, read-only):
    GET /api/health                     -> {"ok": true, "datasets": [...]}
    GET /api/demo?dataset=&k=&runs=&stratify=&random_ties=&seed=  -> text/event-stream (see modal_app/live.py)
Cost guards: 8 CPUs per container, at most 2 containers, idle containers stop after 3 minutes, 10-minute request cap.
"""
# no `from __future__ import annotations` here: FastAPI must see the real `Request` type to inject the request
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ORIGINS = ["https://cfrfs.arafatcodes.dev", "http://127.0.0.1:8094", "http://localhost:8094"]
WORKERS = 8
VERSION = "2026-11-22.1"

app = modal.App("cfrfs-demo")
vol = modal.Volume.from_name("cfrfs-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .pip_install("fuzzy-rough-learn==0.2.2", "scikit-learn==1.9.1", "numpy==2.5.4", "scipy==1.18.1",
                 "pandas==3.1.0", "fastapi[standard]")
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    .add_local_file(os.path.join(ROOT, "scripts", "fetch_cici2023.py"), "/root/fetch_cici2023.py")
    .add_local_python_source("src", "modal_app")
)


@app.cls(image=image, cpu=float(WORKERS), memory=2048, volumes={"/data": vol},
         scaledown_window=180, max_containers=2, timeout=600)
@modal.concurrent(max_inputs=4)
class Demo:
    @modal.enter()
    def setup(self):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        import numpy as np

        from modal_app import live

        self.data = {}
        for name in ("nslkdd", "cici2023"):
            p = f"/data/{name}.npz"
            if os.path.exists(p):
                d = np.load(p)
                self.data[name] = (d["X"], d["y"], [str(n) for n in d["names"]])
        self.pool = ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"))
        list(self.pool.map(live.warm, range(WORKERS)))        # start every worker now, not on the first click

    @modal.exit()
    def teardown(self):
        self.pool.shutdown(cancel_futures=True)

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse, StreamingResponse

        from modal_app import live

        api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        api.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET"], allow_headers=["*"])

        @api.get("/api/health")
        def health():
            return {"ok": True, "datasets": sorted(self.data), "version": VERSION}

        @api.get("/api/demo")
        def demo(dataset: str = "", k: str = "12", runs: str = "10", stratify: str = "1",
                 random_ties: str = "1", seed: str = "0"):
            try:                                       # plain strings here; live.parse does the real checks
                p = live.parse(dict(dataset=dataset, k=k, runs=runs, stratify=stratify,
                                    random_ties=random_ties, seed=seed))
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
            if p["dataset"] not in self.data:
                return JSONResponse({"error": "this dataset is not available yet"}, status_code=503)
            X, y, names = self.data[p.pop("dataset")]

            def stream():
                try:
                    for ev, payload in live.vote_events(X, y, names, pool=self.pool, **p):
                        yield f"event: {ev}\ndata: {json.dumps(payload)}\n\n"
                except Exception as e:                     # details stay in the Modal logs
                    print("demo error:", repr(e), flush=True)
                    yield 'event: error\ndata: {"msg": "the demo failed, please try again"}\n\n'

            return StreamingResponse(stream(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        return api


@app.function(image=image, volumes={"/data": vol}, cpu=2.0, memory=4096, timeout=3 * 3600)
def prepare_cici():
    """Stream the 63 CIC-IoT2023 CSV files once (each deleted after reading) and save the 20,000-row demo array."""
    import shutil
    import subprocess
    import sys

    from modal_app import prepare_data

    out = "/tmp/cici2023"
    subprocess.run([sys.executable, "/root/fetch_cici2023.py", "--out", out], check=True)
    prepare_data.cici2023(out, "/data")
    for f in ("label_counts.json", "SOURCE.txt"):
        shutil.copy(os.path.join(out, f), f"/data/cici2023_{f}")
    vol.commit()
