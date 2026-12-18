"""Plan 1 models. Fit and select using only training and validation data."""

from collections import Counter
from copy import deepcopy

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn


def species_scores(train, y, validation):
    counts = Counter(s for s in train if s)
    positives = Counter(s for s, target in zip(train, y, strict=True) if s and target)
    fallback = y.mean()
    return np.array([positives[s] / counts[s] if s in counts else fallback
                     for s in validation])


def fit_logistic(x, y, validation, targets):
    candidates = []
    uses_alpha = "alpha" in LogisticRegression().get_params()
    for c in (0.001, 0.01, 0.1):
        regularization = {"alpha": 1 / c} if uses_alpha else {"C": c}
        model = LogisticRegression(**regularization, class_weight="balanced", max_iter=1000)
        model.fit(x, y)
        scores = model.predict_proba(validation)[:, 1]
        candidates.append((average_precision_score(targets, scores), c, scores, model))
    _, c, scores, model = max(candidates, key=lambda item: item[0])
    return scores, c, model


def network(name):
    if name == "mlp":
        return nn.Sequential(
            nn.Linear(6000, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(.4),
            nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1),
        )
    if name == "cnn":
        return nn.Sequential(
            nn.Unflatten(1, (1, 6000)),
            nn.Conv1d(1, 8, 9, stride=3, padding=4), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(8, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(4),
            nn.Flatten(), nn.Dropout(.3), nn.Linear(16 * 125, 1),
        )
    raise ValueError(name)


@torch.no_grad()
def predict(model, inputs):
    model.eval()
    return torch.cat([model(batch).flatten().sigmoid()
                      for batch in inputs.split(512)]).cpu().numpy()


def fit_neural(name, x, y, validation, targets, seed, epochs, device="cpu"):
    torch.manual_seed(seed)
    model = network(name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    positive_weight = torch.tensor((y == 0).sum() / y.sum(), dtype=torch.float32)
    loss = nn.BCEWithLogitsLoss(pos_weight=positive_weight.to(device))
    inputs = torch.as_tensor(x, dtype=torch.float32, device=device)
    labels = torch.as_tensor(y, dtype=torch.float32, device=device)
    valid = torch.as_tensor(validation, dtype=torch.float32, device=device)
    best_ap, best_epoch, best_scores = -1, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y), device=device)
        batches = order.chunk((len(y) + 63) // 64)
        if len(batches[-1]) == 1:  # BatchNorm needs at least two examples.
            batches = order.tensor_split(len(batches))
        for ids in batches:
            optimizer.zero_grad()
            batch_loss = loss(model(inputs[ids]).flatten(), labels[ids])
            batch_loss.backward()
            optimizer.step()
        scores = predict(model, valid)
        ap = average_precision_score(targets, scores)
        if ap > best_ap:
            best_ap, best_epoch, best_scores = ap, epoch, scores
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= 4:
            break
    model.load_state_dict(best_state)
    return best_scores, best_epoch, model
