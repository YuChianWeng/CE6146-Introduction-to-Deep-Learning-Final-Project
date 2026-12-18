"""Train on DRIAMS-A, freeze all comparisons, then score internal and external data."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .driams import select, study_split
from .evaluation import evaluate
from .models import fit_logistic, fit_neural, predict, species_scores
from .prepare import DRUGS, ROOT


OUT = Path("results/study")
SEEDS = (42, 43, 44)
EPOCHS = 20


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_data():
    with (ROOT / "metadata.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    x = np.load(ROOT / "spectra.npy", mmap_mode="r")
    if x.shape != (len(rows), 6000) or int((ROOT / "progress.json").read_text()) != len(rows):
        raise ValueError("Incomplete spectra. Finish python -m src.prepare first.")
    groups, split = study_split(rows, x)
    assignments = [dict(site=r["site"], year=r["year"], code=r["code"],
                        group=int(g), split=part)
                   for r, g, part in zip(rows, groups, split, strict=True)]
    write_csv(OUT / "splits.csv", assignments)
    print("Partition sizes", Counter(split.tolist()), flush=True)
    return rows, x, groups, split


def train_drug(drug, rows, features, split, held, device):
    train, y, train_counts = select(rows, split, drug, "train")
    valid, targets, valid_counts = select(rows, split, drug, "validation")
    print(drug, "train", train_counts, "validation", valid_counts, flush=True)
    species = np.array([row["species"].strip() for row in rows])
    species[np.isin(np.char.lower(species), ["na", "nan", "-"])] = ""
    scaler = StandardScaler()
    x = scaler.fit_transform(features[train])
    validation = scaler.transform(features[valid])
    runs = []

    def record(name, scores, **settings):
        run = dict(model=name, validation_ap=float(average_precision_score(targets, scores)),
                   **settings)
        runs.append(run)
        print(drug, run, flush=True)

    record("species", species_scores(species[train], y, species[valid]))
    scores, c, linear = fit_logistic(x, y, validation, targets)
    record("logistic", scores, C=c)
    nets = {"mlp": [], "cnn": []}
    for name in nets:
        for seed in SEEDS:
            scores, epoch, model = fit_neural(name, x, y, validation, targets, seed,
                                              EPOCHS, device)
            record(name, scores, seed=seed, best_epoch=epoch)
            nets[name].append(model)

    # Only frozen models see the held-out features. No test labels are read here.
    test_x = scaler.transform(features[held])
    predictions = dict(
        species=np.array([species_scores(species[train], y, species[held])]),
        logistic=np.array([linear.predict_proba(test_x)[:, 1]]),
    )
    inputs = torch.as_tensor(test_x, dtype=torch.float32, device=device)
    for name, models in nets.items():
        predictions[name] = np.stack([predict(model, inputs) for model in models])
    metadata = dict(train=train_counts, validation=valid_counts, runs=runs)
    return metadata, predictions


def evaluate_drug(rows, groups, split, held, drug, predictions):
    results = {}
    for part in ("test", "external"):
        ids, y, counts = select(rows, split, drug, part)
        positions = np.searchsorted(held, ids)
        if not np.array_equal(held[positions], ids):
            raise ValueError("Prediction alignment failed")
        scores = {name: runs[:, positions] for name, runs in predictions.items()}
        results[part] = dict(counts=counts, **evaluate(y, groups[ids], scores))
    return results


def summary(results):
    table = []
    for drug, sites in results.items():
        for part, data in sites.items():
            base = dict(drug=drug, site="A" if part == "test" else "B",
                        spectra=data["n"], groups=data["groups"], resistant=data["resistant"],
                        prevalence=data["prevalence"], status=data["status"])
            if data["status"] != "evaluated":
                table.append(dict(base, model=None, ap=None, ap_sd=None, auroc=None,
                                  auroc_sd=None, ap_minus_logistic=None, ci_low=None, ci_high=None))
                continue
            metrics = data["models"]
            intervals = data["paired"]["ap_delta_ci95"]
            for model, scores in metrics.items():
                delta = scores["ap"]["mean"] - metrics["logistic"]["ap"]["mean"]
                ci = intervals.get(f"{model} - logistic")
                if model == "species" and intervals.get("logistic - species"):
                    ci = [-v for v in reversed(intervals["logistic - species"])]
                table.append(dict(base, model=model, ap=scores["ap"]["mean"],
                                  ap_sd=scores["ap"]["sd"], auroc=scores["auroc"]["mean"],
                                  auroc_sd=scores["auroc"]["sd"], ap_minus_logistic=delta,
                                  ci_low=ci[0] if ci else None, ci_high=ci[1] if ci else None))
    return table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rows, features, groups, split = load_data()
    held = np.flatnonzero(np.isin(split, ["test", "external"]))
    protocol = dict(drugs=list(DRUGS), seeds=list(SEEDS), split_seed=42, epochs=EPOCHS,
                    device=device, versions=dict(numpy=np.__version__, sklearn=sklearn.__version__,
                                                 torch=torch.__version__),
                    coverage=json.loads((ROOT / "coverage.json").read_text()),
                    partitions=dict(Counter(split.tolist())))
    # Confirm eligibility for the whole panel before exposing any test labels.
    for drug in DRUGS:
        for part in ("train", "validation"):
            select(rows, split, drug, part)
    write_json(OUT / "protocol.json", protocol)
    signature = hashlib.sha256()
    for path in [ROOT / "metadata.csv", ROOT / "index.json", OUT / "protocol.json",
                 OUT / "splits.csv", Path(__file__), Path(__file__).with_name("models.py"),
                 Path(__file__).with_name("driams.py"), Path(__file__).with_name("prepare.py")]:
        signature.update(path.read_bytes())
    key = signature.hexdigest()
    predictions = {}
    for drug in DRUGS:
        report = OUT / f"{drug}.json"
        cache = OUT / f"{drug}.npz"
        if (report.exists() and cache.exists()
                and json.loads(report.read_text())["signature"] == key):
            with np.load(cache) as saved:
                predictions[drug] = dict(saved)
            continue
        with threadpool_limits(limits=4):
            metadata, predictions[drug] = train_drug(drug, rows, features, split, held, device)
        np.savez(cache, **predictions[drug])
        write_json(report, dict(signature=key, **metadata))
    results = {}
    for drug in DRUGS:
        print("Scoring", drug, flush=True)
        results[drug] = evaluate_drug(rows, groups, split, held, drug, predictions[drug])
    write_json(OUT / "metrics.json", results)
    write_csv(OUT / "summary.csv", summary(results))
    print(f"Saved results in {OUT}")


if __name__ == "__main__":
    main()
