"""Execute every notebook top to bottom and save the fresh outputs in place.

    python scripts/run_notebooks.py            # run all notebooks, write outputs
    python scripts/run_notebooks.py --check    # run without writing (used by CI)

Each notebook runs in its own folder, so relative data paths work exactly as in Jupyter.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SKIP = {
    "Web Scraping/Amazon Web Scraper Project.ipynb": "scrapes a live web page and sends e-mail",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="execute but do not write outputs")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per cell")
    args = ap.parse_args()

    failures = 0
    for path in sorted(ROOT.rglob("*.ipynb")):
        rel = path.relative_to(ROOT).as_posix()
        if ".ipynb_checkpoints" in rel:
            continue
        if rel in SKIP:
            print(f"skip  {rel}  ({SKIP[rel]})")
            continue
        nb = nbformat.read(path, as_version=4)
        start = time.perf_counter()
        try:
            NotebookClient(nb, timeout=args.timeout, kernel_name="python3",
                           resources={"metadata": {"path": str(path.parent)}}).execute()
        except Exception as exc:  # noqa: BLE001 - report every failing notebook
            failures += 1
            print(f"FAIL  {rel}\n      {str(exc).strip().splitlines()[-1]}")
            continue
        if not args.check:
            nbformat.write(nb, path)
        print(f"ok    {rel}  ({time.perf_counter() - start:.0f} s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
