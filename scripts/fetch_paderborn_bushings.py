"""Download the Paderborn bushing tests, check them, and rebuild the bundled characteristics table.

The raw data (Zenodo record 14851317, CC BY 4.0, about 2.2 GB) is not part of FormaMech. This
script downloads the four bushing archives into a cache folder, checks each against the size and
MD5 that Zenodo publishes, reduces them to first-harmonic stiffness and loss angle per run plus
phase-averaged loops (see :mod:`piginot.datasets.paderborn_bushings` for the processing and where
it departs from the authors' MATLAB script), and writes the table::

    python scripts/fetch_paderborn_bushings.py --cache-dir ~/.cache/formamech/paderborn
    python scripts/fetch_paderborn_bushings.py --cache-dir DIR --no-download   # use files already there

By default the table goes to ``src/piginot/datasets/data/paderborn_bushings_characteristics.json``,
the copy the Workbench and the tests read. Decoding takes about three minutes per archive on one
core; ``--jobs`` decodes archives in parallel.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from piginot.datasets.paderborn_bushings import (
    ATTRIBUTION,
    BUSHINGS,
    CHARACTERISTICS_SCHEMA,
    DATASET_DOI,
    DATASET_URL,
    LICENSE,
    build_characteristics,
    characterize_archive,
    fetch_archive,
    verify_archive,
)

DEFAULT_OUT = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "piginot"
    / "datasets"
    / "data"
    / "paderborn_bushings_characteristics.json"
)


def _decode(path: str) -> dict[str, Any]:
    return characterize_archive(Path(path))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--cache-dir", type=Path, required=True, help="where the archives are kept"
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="table to write")
    ap.add_argument(
        "--bushings", nargs="+", default=list(BUSHINGS), choices=list(BUSHINGS)
    )
    ap.add_argument(
        "--no-download", action="store_true", help="only use archives already cached"
    )
    ap.add_argument("--jobs", type=int, default=1, help="archives decoded in parallel")
    args = ap.parse_args(argv)

    archives: dict[str, Path] = {}
    sources: list[dict[str, Any]] = []
    for b in args.bushings:
        name = f"{b}.zip"
        path = args.cache_dir / name
        if not args.no_download:
            print(f"fetching {name} ...", flush=True)
            path = fetch_archive(name, args.cache_dir)
        report = verify_archive(path, name)
        status = "ok" if report["ok"] else "MISMATCH"
        print(
            f"{name}: {report['bytes']} bytes, md5 {report['md5']} ({status})",
            flush=True,
        )
        if not report["ok"]:
            print(
                f"refusing {name}: it does not match the published MD5", file=sys.stderr
            )
            return 2
        archives[b] = path
        sources.append({k: report[k] for k in ("name", "bytes", "md5", "sha256")})

    if args.jobs <= 1:
        doc = build_characteristics(archives, verify=False)
        doc["dataset"]["sources"] = sources
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            decoded = list(
                pool.map(_decode, [str(archives[b]) for b in sorted(archives)])
            )
        template = build_characteristics({}, verify=False)
        doc = {
            **template,
            "schema": CHARACTERISTICS_SCHEMA,
            "dataset": {
                "doi": DATASET_DOI,
                "url": DATASET_URL,
                "license": LICENSE,
                "attribution": ATTRIBUTION,
                "sources": sources,
            },
            "bushings": decoded,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    n_rows = sum(len(b["rows"]) for b in doc["bushings"])
    print(f"wrote {args.out} ({n_rows} dynamic runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
