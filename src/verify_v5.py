"""Verify saved v4/v5 submissions, the v4 horizon blend and frozen-score validation."""
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from train_v5 import CUT, MODELS, ROOT, TYPES, calibrate
from validation import assign_time_folds


def check_csv(path, expected, test, sample):
    df = pd.read_csv(path, float_precision="round_trip")
    assert list(df) == list(sample) == ["id", "isFraud"]
    assert df.id.is_unique and df.id.equals(test.id) and df.id.equals(sample.id)
    p = df.isFraud.to_numpy()
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
    np.testing.assert_array_equal(p, expected)
    assert (p[test.type.isin(["CASH_IN", "DEBIT"])] == 0).all()
    print(path.name, len(df), sha256(path.read_bytes()).hexdigest())
    return p


def metrics(y, p):
    # Count positive scores below each negative; training code counts negatives above positives.
    pos = np.sort(p[y == 1])
    neg = p[y == 0]
    left = np.searchsorted(pos, neg)
    wrong = left.sum()
    ties = (np.searchsorted(pos, neg, side="right") - left).sum()
    auc = 1 - (wrong + ties / 2) / (len(pos) * len(neg))
    np.testing.assert_allclose(auc, roc_auc_score(y, p), rtol=0, atol=1e-14)
    return int(wrong), int(ties), round(auc, 10), round(average_precision_score(y, p), 9)


def main():
    train, test, sample = (pd.read_csv(ROOT / "data" / f"{s}.csv")
                           for s in ("train", "test", "sample_submission"))
    y = train.isFraud.to_numpy()
    kind = train.type.to_numpy()
    fold = assign_time_folds(train.step.to_numpy())
    pure, horizon = (np.load(MODELS / f"test_v4_champion_{s}.npy") for s in ("pure", "horizon"))
    tail = .8 * np.load(MODELS / "test_tail_censored_v4.npy") + .2 * np.load(MODELS / "test_tail_censored_lgb.npy")
    w = .5 * np.clip((test.step.to_numpy() - 695) / 24, 0, 1)
    m = test.type.isin(TYPES).to_numpy() & (w > 0)
    replay = pure.copy()
    replay[m] = (1 - w[m]) * pure[m] + w[m] * tail[m]
    np.testing.assert_array_equal(replay, horizon)
    print("Horizon-adjusted rows", np.count_nonzero(horizon != pure))
    shipped = check_csv(ROOT / "submission_v4.csv", horizon.round(8), test, sample)
    check_csv(ROOT / "submissions/submission_v4_pure.csv", pure.round(8), test, sample)
    base = np.load(MODELS / "oof_v4_champion.npy")
    print("v4 OOF", metrics(y, base))
    for name in ("candidate", "tail_only"):
        p = np.load(MODELS / f"test_v5_{name}.npy")
        check_csv(ROOT / f"submissions/submission_v5_{name}.csv", p, test, sample)
        print("Differences at common 8-digit precision vs shipped v4", (p.round(8) != shipped).sum())
        o = np.load(MODELS / f"oof_v5_{name}.npy")
        assert o.shape == y.shape and np.isfinite(o).all() and ((0 <= o) & (o <= 1)).all()
        print(name, "OOF", metrics(y, o))
        print("Within-fold inversion deltas", [
            metrics(y[fold == f], o[fold == f])[0] - metrics(y[fold == f], base[fold == f])[0]
            for f in np.unique(fold)])
        if name == "tail_only":
            allowed = np.isin(kind, TYPES) & (base < CUT)
            np.testing.assert_array_equal(o[~allowed], base[~allowed])
            for f in np.unique(fold):
                ix = np.flatnonzero(fold == f)
                hours = train.step.to_numpy()[ix]
                for block in np.array_split(np.unique(hours), 5):
                    sub = np.isin(hours, block)
                    actual = calibrate(base, y, kind, ix[~sub], ix[sub])
                    np.testing.assert_array_equal(actual, o[ix[sub]])
            combined = np.r_[base, pure]
            actual = calibrate(combined, np.r_[y, np.full(len(test), -1)],
                               np.r_[kind, test.type.to_numpy()], np.arange(len(y)),
                               np.arange(len(y), len(combined)))
            np.testing.assert_array_equal(actual, p)
    for f in range(1, 5):
        ix = np.flatnonzero(fold == f)
        out = calibrate(base, y, kind, np.flatnonzero(fold < f), ix)
        print("Forward calibration", f, "v4", metrics(y[ix], base[ix]), "calibrated", metrics(y[ix], out))


if __name__ == "__main__":
    main()
