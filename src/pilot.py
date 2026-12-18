"""Run the validation-only Plan 1 pilot with python -m src.pilot."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .driams import load_year, select, split_groups
from .models import fit_logistic, fit_neural, species_scores


def compare(rows, features, split, drug, epochs):
    train, y, train_counts = select(rows, split, drug, "train")
    valid, targets, valid_counts = select(rows, split, drug, "validation")
    scaler = StandardScaler().fit(features[train])
    x = scaler.transform(features[train])
    validation = scaler.transform(features[valid])
    species = np.array([row["species"].strip() for row in rows])
    species[np.isin(np.char.lower(species), ["na", "nan", "-"])] = ""
    runs = []

    def record(model, scores, **settings):
        runs.append(dict(model=model, **settings,
                         ap=float(average_precision_score(targets, scores)),
                         auroc=float(roc_auc_score(targets, scores))))
        print(runs[-1], flush=True)

    record("species", species_scores(species[train], y, species[valid]))
    scores, c, _ = fit_logistic(x, y, validation, targets)
    record("logistic", scores, C=c)
    for name in ("mlp", "cnn"):
        for seed in (42, 43, 44):
            scores, epoch, _ = fit_neural(name, x, y, validation, targets, seed, epochs)
            record(name, scores, seed=seed, best_epoch=epoch)

    summary = {}
    for name in ("species", "logistic", "mlp", "cnn"):
        subset = [r for r in runs if r["model"] == name]
        summary[name] = {}
        for metric in ("ap", "auroc"):
            values = [r[metric] for r in subset]
            summary[name][metric] = dict(
                mean=float(np.mean(values)),
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
            )
    return dict(train_counts=train_counts, validation_counts=valid_counts,
                validation_prevalence=float(targets.mean()), runs=runs, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/pilot"))
    parser.add_argument("--out", type=Path, default=Path("results/pilot"))
    parser.add_argument("--year", default="2015")
    parser.add_argument("--drug", default="Ciprofloxacin")
    parser.add_argument("--epochs", default=20, type=int)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(4)
    rows, x = load_year(args.root, args.year, args.drug)
    groups, split = split_groups(rows, x)
    totals = x.sum(axis=1, dtype=np.float64)
    report = dict(site="DRIAMS-A", year=args.year, drug=args.drug,
                  evaluation="validation only", split_seed=42, max_epochs=args.epochs,
                  spectra=len(rows), groups=int(len(np.unique(groups))),
                  split_counts=dict(Counter(split.tolist())),
                  bin_sum_quantiles=np.quantile(totals, [0, .5, 1]).tolist(),
                  versions=dict(numpy=np.__version__, sklearn=sklearn.__version__,
                                torch=torch.__version__))
    print(report, flush=True)
    with threadpool_limits(limits=4):
        report.update(compare(rows, x, split, args.drug, args.epochs))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "splits.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["code", "group", "split"])
        for row, group, part in zip(rows, groups, split, strict=True):
            writer.writerow([row["code"], group, part])
    path = args.out / "validation.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved validation results to {path}")


if __name__ == "__main__":
    main()
