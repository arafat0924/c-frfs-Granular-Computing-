"""Build the public site (static files + live runs on Modal) into webapp/dist/.

    .venv\\Scripts\\python.exe -m webapp.build_static [--api https://...modal.run]

--api is the Modal endpoint for live runs; without it the URL saved in webapp/api_url.txt is used.

dist/index.html             the page, with the API calls pointed at the files below
dist/results/<set>.json     what /api/results?set=<set> returns
dist/figures/<set>/*.png    the charts
dist/fonts/                 Lexend, served with the page (no Google Fonts request)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil

from webapp import server

DIST = os.path.join(server.HERE, "dist")
API_FILE = os.path.join(server.HERE, "api_url.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", help="Modal endpoint for live runs, e.g. https://<you>--cfrfs-demo-demo-web.modal.run")
    a = ap.parse_args()
    api = a.api or (open(API_FILE, encoding="utf-8").read().strip() if os.path.exists(API_FILE) else "")
    if not re.fullmatch(r"https://[a-z0-9.-]+(:[0-9]+)?", api.rstrip("/")):
        raise SystemExit("give --api https://... (the Modal URL printed by `modal deploy`), or save it in webapp/api_url.txt")
    api = api.rstrip("/")
    with open(API_FILE, "w", encoding="utf-8") as f:
        f.write(api + "\n")

    if os.path.isdir(DIST):
        shutil.rmtree(DIST)
    os.makedirs(os.path.join(DIST, "results"))

    with open(os.path.join(server.HERE, "index.html"), encoding="utf-8") as f:
        html = f.read()
    swaps = [("fetch(location.origin + '/api/results?set=' + set)", "fetch('results/' + set + '.json')"),
             ('href="/figures/${set}/', 'href="figures/${set}/'),
             ('src="/figures/${set}/', 'src="figures/${set}/'),
             ("const API_BASE = '';", f"const API_BASE = {json.dumps(api)};")]
    for old, new in swaps:
        if old not in html:
            raise SystemExit(f"index.html changed, cannot find: {old}")
        html = html.replace(old, new)
    with open(os.path.join(DIST, "index.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(html)

    for name, (folder, _) in server.SETS.items():
        res = server.read_results(name)
        with open(os.path.join(DIST, "results", name + ".json"), "w", encoding="utf-8") as f:
            json.dump(res, f, separators=(",", ":"))
        out = os.path.join(DIST, "figures", name)
        os.makedirs(out)
        for fig in res["figures"]:
            shutil.copy2(os.path.join(server.ROOT, folder, "figures", fig), out)

    shutil.copytree(os.path.join(server.HERE, "fonts"), os.path.join(DIST, "fonts"))

    n = sum(len(fs) for _, _, fs in os.walk(DIST))
    size = sum(os.path.getsize(os.path.join(d, x)) for d, _, fs in os.walk(DIST) for x in fs)
    print(f"wrote {n} files, {size / 1e6:.1f} MB, to {DIST} (live runs: {api})")


if __name__ == "__main__":
    main()
