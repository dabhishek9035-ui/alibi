"""v10: v4 horizon anchor, personal amount/hour neighbors and cross-version corroboration.

Run from the repo root with python src/train_v10.py. The final block is scored
only after blend selection. Inputs are the existing batch competition artifacts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier
from scipy.special import logit, expit
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds, CANDIDATE_TYPES

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
VERSIONS = ("v4", "v5", "v6", "v7")


def personal_neighbors(frame):
    """Reference this customer's other episodes in the same transaction modality."""
    # A cash-in and a cash-out can use the same cash agent; a payment and debit
    # can use the same merchant. Transfer amounts have their own scale.
    modality = frame.type.replace(
        {"CASH_IN": "cash", "CASH_OUT": "cash", "DEBIT": "merchant", "PAYMENT": "merchant"}
    )
    step = frame.step.to_numpy()
    amount = np.log1p(frame.amount.to_numpy())
    party = frame.nameDest.to_numpy()
    result = np.full((len(frame), 7), np.nan, dtype=np.float32)
    for rows in frame.groupby([frame.nameOrig, modality], sort=False).indices.values():
        if len(rows) < 2:
            continue
        for batch in np.array_split(rows, (len(rows) + 127) // 128):
            gap = np.abs(step[batch, None] - step[rows])
            hour = gap % 24
            hour = np.minimum(hour, 24 - hour)
            delta = amount[batch, None] - amount[rows]
            valid = gap > 30
            dist = (delta / 0.55) ** 2 + (hour / 2.0) ** 2
            kernel = np.exp(-0.5 * dist) * valid
            count = valid.sum(axis=1)
            result[batch, 0] = count
            result[batch, 1] = kernel.sum(axis=1) / np.maximum(count, 1)
            masked = np.where(valid, dist, np.inf)
            result[batch, 2] = masked.min(axis=1)
            if len(rows) >= 3:
                result[batch, 3] = np.partition(masked, 2, axis=1)[:, 2]
            same = party[batch, None] == party[rows]
            result[batch, 4] = np.where(valid & same, dist, np.inf).min(axis=1)
            result[batch, 5] = np.where(valid & ~same, dist, np.inf).min(axis=1)
            near_time = valid & (hour <= 2)
            result[batch, 6] = ((near_time & (delta <= 0)).sum(axis=1) + 0.5) / (
                near_time.sum(axis=1) + 1
            )
    return np.nan_to_num(result, nan=-1, posinf=-1)


def specialist(frame, y, folds, n):
    base = pl.scan_parquet(ROOT / "data/features_v4_base.parquet")
    cols = [c for c in base.collect_schema().names() if c not in {"dist_sim_start", "dist_sim_end"}]
    neighbors = personal_neighbors(frame)
    matrix = base.select(cols).collect()
    np.testing.assert_allclose(matrix["amount"].to_numpy(), frame.amount.to_numpy(), rtol=1e-6)
    x = np.column_stack([matrix.to_numpy().astype("float32"), neighbors])
    del matrix
    active = frame.type.isin(CANDIDATE_TYPES).to_numpy()
    p = np.zeros(len(frame))
    for end in (1, 2, 3, 4, 5):
        fit = np.flatnonzero((folds < end) & active[:n])
        target = (
            np.flatnonzero((folds == end) & active[:n]) if end < 5 else n + np.flatnonzero(active[n:])
        )
        m = CatBoostClassifier(
            iterations=520,
            depth=6,
            learning_rate=0.09,
            task_type="GPU",
            random_seed=1001,
            verbose=False,
            allow_writing_files=False,
            thread_count=4,
        )
        m.fit(x[fit], y[fit])
        p[target] = m.predict_proba(x[target])[:, 1]
        print("Finished personal-history model", end, flush=True)
    return p


def loss(y, p):
    neg = np.sort(p[y == 0])
    pos = p[y == 1]
    lo, hi = (np.searchsorted(neg, pos, side=s) for s in ("left", "right"))
    return int((len(neg) - hi).sum()) + 0.5 * (hi - lo).sum()


def metrics(y, p):
    return (loss(y, p), round(roc_auc_score(y, p), 10), round(average_precision_score(y, p), 9))


def predict(logits, mask, weights):
    out = np.zeros(len(mask))
    out[mask] = expit(np.sum(logits[mask] * weights, axis=1))
    return out


def main():
    tr, te = (pd.read_csv(ROOT / "data" / f"{name}.csv") for name in ("train", "test"))
    n = len(tr)
    y = tr.isFraud.to_numpy()
    f = assign_time_folds(tr.step.to_numpy())
    frame = pd.concat([tr.drop(columns="isFraud"), te], ignore_index=True)
    mask = frame.type.isin(CANDIDATE_TYPES).to_numpy()
    raw = [
        np.r_[
            np.load(MODELS / f"oof_{v}_champion.npy"), np.load(MODELS / f"test_{v}_champion_horizon.npy")
        ]
        for v in VERSIONS
    ]
    for version, scores in zip(VERSIONS, raw):
        if (
            len(scores) != len(frame)
            or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))
        ):
            raise ValueError(f"Invalid saved probabilities for {version}")
    expert = specialist(frame, y, f, n)
    raw.append(expert)
    # Fold zero supplies warm-up labels. All reported v10 rows have forward expert scores.
    a = logit(np.clip(np.column_stack(raw), 1e-12, 1 - 1e-12))
    # The v6/v7 corroboration block splits its share equally.
    # Small fixed grid. Keep a v4 anchor and use the same weights for all types.
    options = [
        (v4, (1 - v4 - e) * (1 - later), (1 - v4 - e) * later * 0.5, (1 - v4 - e) * later * 0.5, e)
        for v4 in (0.15, 0.30, 0.50, 1.0)
        for later in (0, 0.5, 1.0)
        for e in (0, 0.08, 0.16)
        if v4 + e <= 1
    ]

    def choose(blocks):
        def objective(w):
            values = []
            for b in blocks:
                rows = np.flatnonzero(f == b)
                p = predict(a[rows], mask[rows], w)
                values.append(loss(y[rows], p) / loss(y[rows], raw[0][rows]))
            return np.mean(values)

        return min(options, key=objective)

    w = choose((1, 2, 3))
    print("Locked weights (v4,v5,v6,v7,personal)", w, flush=True)
    pred = predict(a, mask, w)
    for name, ix in [
        ("development", np.flatnonzero((f >= 1) & (f <= 3))),
        ("final block", np.flatnonzero(f == 4)),
    ]:
        for lab, p in zip((*VERSIONS, "v10"), [*raw[: len(VERSIONS)], pred]):
            print(name, lab, metrics(y[ix], p[ix]), flush=True)
    # Compare to the same blend with personal-history weight redistributed proportionally.
    ablation = np.array(w)
    ablation[-1] = 0
    ablation /= ablation.sum()
    idx = np.flatnonzero(f == 4)
    print("Final block without personal expert", metrics(y[idx], predict(a[idx], mask[idx], ablation)))
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    assert list(sample) == ["id", "isFraud"] and sample.id.equals(te.id) and te.id.is_unique
    test = pred[n:]
    assert np.isfinite(test).all() and np.all((0 <= test) & (test <= 1)) and not test[~mask[n:]].any()
    target = ROOT / "submissions/submission_v10.csv"
    sample.assign(isFraud=test).to_csv(target, index=False)
    check = pd.read_csv(target, float_precision="round_trip")
    np.testing.assert_array_equal(check.isFraud, test)
    assert check.id.equals(te.id)
    print(
        "v4 plus personal model",
        metrics(y[idx], predict(a[idx], mask[idx], (0.84, 0, 0, 0, 0.16))),
        "(v4 plus personal model, final block)",
    )
    # Omit warm-up predictions; include row IDs so the evaluation scope is explicit.
    valid = f >= 1
    np.savez_compressed(
        MODELS / "v10_forward.npz",
        id=tr.id.to_numpy()[valid],
        pred=pred[:n][valid],
        fold=f[valid],
        weights=np.asarray(w),
    )
    print("Verified", target, len(test), flush=True)


if __name__ == "__main__":
    main()
