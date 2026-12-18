"""Validate the cached DRIAMS archive and pack its spectra in bounded memory."""

import argparse
import csv
import io
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.fetch_study import BLOCK, CachedZip, block_path
from .driams import read_bins


ROOT = Path("data/study")
DRUGS = ("Ciprofloxacin", "Ceftriaxone", "Gentamicin")
COHORTS = [("A", str(y)) for y in range(2015, 2019)] + [("B", "2018")]


def match_rows(table, names, site, year):
    required = {"code", "species", *DRUGS}
    if site == "A":
        required.add("patient_no")
    if not required.issubset(table.fieldnames):
        raise ValueError(f"{site} {year} missing {required - set(table.fieldnames)}")
    by_code = {}
    for row in table:
        if row["code"] in by_code:
            raise ValueError("Duplicate spectrum code in metadata")
        by_code[row["code"]] = {k: row[k].strip() for k in required}
    codes = [Path(name).stem for name in names]
    if not codes or len(codes) != len(set(codes)) or set(codes) - by_code.keys():
        raise ValueError(f"{site} {year} has missing or ambiguous metadata")
    rows = [dict(by_code[code], site=site, year=year) for code in codes]
    return rows, dict(site=site, year=year, metadata=len(by_code), matched=len(rows),
                      missing_spectrum=len(by_code) - len(rows))


def cohort(archive):
    rows, paths, coverage = [], [], []
    for site, year in COHORTS:
        prefix = f"DRIAMS-{site}"
        suffix = "strat" if site == "A" else "clean"
        text = archive.read(f"{prefix}/id/{year}/{year}_{suffix}.csv").decode("utf-8-sig")
        table = csv.DictReader(io.StringIO(text))
        names = sorted(p for p in archive.namelist()
                       if p.startswith(f"{prefix}/binned_6000/{year}/") and p.endswith(".txt"))
        records, counts = match_rows(table, names, site, year)
        rows.extend(records)
        paths.extend(names)
        coverage.append(counts)
    return rows, paths, coverage


def open_archive():
    global _zip
    _zip = zipfile.ZipFile(CachedZip())


def unpack(names):
    values = np.empty((len(names), 6000), dtype=np.float32)
    for i, name in enumerate(names):
        with _zip.open(name) as raw:
            values[i] = read_bins(io.TextIOWrapper(raw, encoding="utf-8-sig"), name)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Process blocks as they download")
    args = parser.parse_args()
    with zipfile.ZipFile(CachedZip()) as archive:
        rows, paths, coverage = cohort(archive)
        print(coverage, flush=True)
        signature = [(p, archive.getinfo(p).CRC) for p in paths]
        with (ROOT / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
            fields = ["site", "year", "code", "patient_no", "species", *DRUGS]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        (ROOT / "coverage.json").write_text(json.dumps(coverage, indent=2))
        progress = ROOT / "progress.json"
        matrix = ROOT / "spectra.npy"
        marker = ROOT / "index.json"
        index = json.dumps(signature)
        if marker.exists() and marker.read_text() != index:
            raise ValueError("Archive contents changed. Use a fresh study directory.")
        marker.write_text(index)
        resume = matrix.exists() and progress.exists()
        x = np.lib.format.open_memmap(matrix, mode="r+" if resume else "w+",
                                      dtype="float32", shape=(len(rows), 6000))
        start = int(progress.read_text()) if resume else 0
        with ProcessPoolExecutor(max_workers=3, initializer=open_archive) as pool:
            while start < len(paths):
                stop = min(start + 1024, len(paths))
                chunk = paths[start:stop]
                first = archive.getinfo(chunk[0])
                last = archive.getinfo(chunk[-1])
                end = (last.header_offset + last.compress_size + 512) // BLOCK
                for number in range(first.header_offset // BLOCK, end + 1):
                    deadline = time.monotonic() + 300
                    while not block_path(number).exists():
                        if not args.wait or time.monotonic() > deadline:
                            raise FileNotFoundError(f"Download block {number} and resume")
                        time.sleep(2)
                offset = start
                batches = [chunk[i:i+128] for i in range(0, len(chunk), 128)]
                for values in pool.map(unpack, batches):
                    x[offset:offset+len(values)] = values
                    offset += len(values)
                x.flush()
                temp = progress.with_suffix(".tmp")
                temp.write_text(str(stop))
                temp.replace(progress)
                start = stop
                if start % 5120 == 0 or start == len(rows):
                    print(f"Validated {start}/{len(rows)} spectra", flush=True)


if __name__ == "__main__":
    main()
