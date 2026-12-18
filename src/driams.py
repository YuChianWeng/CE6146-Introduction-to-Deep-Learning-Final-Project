"""Load DRIAMS spectra and split before applying any drug-specific mask."""

import csv
import hashlib
from collections import Counter

import numpy as np


def label(raw):
    value = raw.strip().upper()
    if value in {"S", "R", "I"}:
        return value
    if value in {"", "-", "NA", "NAN"}:
        return "missing"
    return "unrecognised"


def spectrum(path):
    with path.open(encoding="utf-8-sig") as f:
        return read_bins(f, path)


def read_bins(f, path):
    if f.readline().split() != ["bin_index", "binned_intensity"]:
        raise ValueError(f"Unexpected spectrum header: {path}")
    bins = np.loadtxt(f)
    if bins.shape != (6000, 2) or not np.array_equal(bins[:, 0], np.arange(6000)):
        raise ValueError(f"Expected bins 0 through 5999: {path}")
    x = bins[:, 1].astype(np.float32)
    if not np.isfinite(x).all() or not x.any():
        raise ValueError(f"Empty or non-finite spectrum: {path}")
    return x


def load_year(root, year, drug):
    site = root / "DRIAMS-A"
    path = site / "id" / year / f"{year}_strat.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = {"code", "species", "patient_no", drug} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        rows = sorted(reader, key=lambda row: row["code"])
    codes = [row["code"] for row in rows]
    if len(codes) != len(set(codes)) or not codes:
        raise ValueError("Expected a nonempty table of unique spectrum codes")
    files = {p.stem: p for p in (site / "binned_6000" / year).glob("*.txt")}
    absent = set(codes) - files.keys()
    if absent:
        raise ValueError(f"{len(absent)} spectra missing, check the dataset download")
    x = np.empty((len(rows), 6000), dtype=np.float32)
    for i, code in enumerate(codes):
        x[i] = spectrum(files[code])
    return rows, x


def patient_groups(rows, x):
    """Merge patients linked by identical spectra, including transitive matches."""
    parents = {}
    first = {}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    patients = [r["patient_no"].strip() for r in rows]
    for patient, values in zip(patients, x, strict=True):
        if patient.lower() in {"", "-", "na", "nan"}:
            raise ValueError("Missing patient_no in a patient-grouped dataset")
        parents.setdefault(patient, patient)
        digest = hashlib.sha256(values.tobytes()).digest()
        other = first.setdefault(digest, patient)
        parents[find(patient)] = find(other)

    _, indices = np.unique([find(p) for p in patients], return_inverse=True)
    return indices, first


def assign(n, seed=42):
    order = np.random.default_rng(seed).permutation(n)
    assignment = np.full(n, "test", dtype="U10")
    assignment[order[:round(n * .70)]] = "train"
    assignment[order[round(n * .70):round(n * .85)]] = "validation"
    return assignment


def split_groups(rows, x):
    groups, _ = patient_groups(rows, x)
    return groups, assign(int(groups.max()) + 1)[groups]


def study_split(rows, x):
    """Keep pilot assignments and extend them to additional patients and years."""
    n = sum(row["site"] == "A" for row in rows)
    pilot = sum(row["year"] == "2015" for row in rows)
    if not 0 < pilot < n < len(rows) or not all(
        (i < n) == (row["site"] == "A") and (i < pilot) == (row["year"] == "2015")
        for i, row in enumerate(rows)
    ):
        raise ValueError("Expected 2015 first, then later A years, then B")
    groups, digests = patient_groups(rows[:n], x[:n])
    pilot_split = split_groups(rows[:pilot], x[:pilot])[1]
    count = int(groups.max()) + 1
    fixed = np.full(count, "", dtype="U10")
    for group, part in zip(groups[:pilot], pilot_split, strict=True):
        if fixed[group] and fixed[group] != part:
            raise ValueError("Duplicate links conflict with the pilot split")
        fixed[group] = part
    free = fixed == ""
    fixed[free] = assign(int(free.sum()))
    parts = list(fixed[groups])
    all_groups = groups.tolist()
    external = {}
    for values in x[n:]:
        digest = hashlib.sha256(values.tobytes()).digest()
        all_groups.append(external.setdefault(digest, count + len(external)))
        parts.append("overlap" if digest in digests else "external")
    return np.asarray(all_groups), np.asarray(parts)


def select(rows, split, drug, part):
    """Read only the requested partition's labels."""
    ids = np.flatnonzero(split == part)
    labels = np.array([label(rows[i][drug]) for i in ids], dtype=str)
    counts = dict(Counter(labels.tolist()))
    keep = np.isin(labels, ["S", "R"])
    y = (labels[keep] == "R").astype(np.int64)
    if part in {"train", "validation"} and len(np.unique(y)) != 2:
        raise ValueError(f"{drug} needs both R and S in {part}: {counts}")
    return ids[keep], y, counts
