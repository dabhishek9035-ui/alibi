"""Evaluate v5 refinements within each frozen v4 OOF block, then score test.csv."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from features_v5 import compute_v5_addons
from reputation_v5 import soft_graph
from train_nn_v4 import DualStreamTabularNet
from validation import assign_time_folds

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
TYPES = ("CASH_OUT", "TRANSFER")
CUT = 0.03


def losses(y, p):
    neg = np.sort(p[y == 0])
    pos = p[y == 1]
    hi = np.searchsorted(neg, pos, side="right")
    return (len(neg) - hi).sum(), (hi - np.searchsorted(neg, pos)).sum()


def report(name, y, p):
    wrong, tied = losses(y, p)
    print(
        f"{name}: inversions={wrong} ties={tied} ROC={roc_auc_score(y,p):.10f} "
        f"AP={average_precision_score(y,p):.9f}",
        flush=True,
    )


def tail_curve(p, power):
    return CUT * (p / CUT) ** power


def calibrate(p, y, kind, fit, query):
    """Choose a boundary-anchored monotone curve by cross-type ranking loss."""
    result = p[query].copy()
    train = fit[p[fit] < CUT]
    best = (np.inf, 1.0, 1.0)
    # Visit identity first so a flat loss surface leaves probabilities unchanged.
    grid = (1.0, 0.95, 1.05, 0.9, 1.1)
    for a in grid:
        for b in grid:
            z = p[train].copy()
            for tp, power in zip(TYPES, (a, b)):
                mask = kind[train] == tp
                z[mask] = tail_curve(z[mask], power)
            wrong, ties = losses(y[train], z)
            loss = wrong + 0.5 * ties
            if loss < best[0]:
                best = loss, a, b
    for tp, power in zip(TYPES, best[1:]):
        mask = (kind[query] == tp) & (result < CUT)
        if power != 1.0:
            result[mask] = tail_curve(result[mask], power)
    return result


def neural(x, y, q):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(73)
    # Both transforms are fit exclusively on the specialist's training block.
    from sklearn.preprocessing import QuantileTransformer

    qt = QuantileTransformer(n_quantiles=min(128, len(x)), output_distribution="normal", random_state=73)
    qt.fit(x)
    sl = np.sign(x) * np.log1p(np.abs(x))
    mean, std = sl.mean(0), sl.std(0).clip(0.001)

    def transform(v):
        logpart = (np.sign(v) * np.log1p(np.abs(v)) - mean) / std
        return torch.as_tensor(np.column_stack([qt.transform(v), logpart.clip(-8, 8)]), device=device)

    xt = transform(x)
    yt = torch.as_tensor(y.astype("float32"), device=device)
    net = DualStreamTabularNet(xt.shape[1], hidden_dim=48, n_blocks=2).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    criterion = torch.nn.BCEWithLogitsLoss()
    for _ in range(8):
        for batch in torch.randperm(len(y), device=device).split(512):
            opt.zero_grad()
            criterion(net(xt[batch]), yt[batch]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return np.concatenate(
            [net(transform(q[i : i + 8192])).sigmoid().cpu().numpy() for i in range(0, len(q), 8192)]
        )


def specialist_stage(x, y, fit, query):
    xf, xq = x[fit], x[query]
    models = [
        LGBMClassifier(n_estimators=90, num_leaves=15, verbosity=-1, n_jobs=4, random_state=73),
        CatBoostClassifier(
            iterations=90,
            depth=4,
            verbose=False,
            allow_writing_files=False,
            task_type="GPU" if torch.cuda.is_available() else "CPU",
            thread_count=4,
            random_seed=73,
        ),
        XGBClassifier(n_estimators=90, max_depth=3, tree_method="hist", n_jobs=4, random_state=73),
    ]
    preds = []
    for model in models:
        model.fit(xf, y[fit])
        preds.append(model.predict_proba(xq)[:, 1])
    preds.append(neural(xf, y[fit], xq))
    return np.column_stack(preds)


def refine(x, y, kind, base, groups, query, stage1_audit=None):
    """Each of the three supervised stages and calibration gets disjoint labels."""
    pred = base.copy()
    for tp in TYPES:
        fits = [r[kind[r] == tp] for r in groups]
        target = query[kind[query] == tp]
        todo = np.concatenate([*fits[1:], target])
        s1 = LGBMClassifier(n_estimators=90, num_leaves=15, verbosity=-1, n_jobs=4, random_state=73)
        s1.fit(x[fits[0]], y[fits[0]])
        if stage1_audit is not None:
            # Paired Stage-1 ablation holds rows, tree settings and graph scores fixed.
            without_rep = np.column_stack([x[:, :-7], x[:, -3:]])
            control = LGBMClassifier(**s1.get_params()).fit(without_rep[fits[0]], y[fits[0]])
            stage1_audit[0, target] = control.predict_proba(without_rep[target])[:, 1]
            stage1_audit[1, target] = s1.predict_proba(x[target])[:, 1]
        x2 = np.column_stack([x[todo], s1.predict_proba(x[todo])[:, 1].astype("float32")])
        a, b = len(fits[1]), len(fits[2])
        s2 = specialist_stage(x2, y[todo], np.arange(a), np.arange(a, len(todo)))
        remaining = todo[a:]
        x3 = np.column_stack([x2[a:], s2]).astype("float32")
        s3 = specialist_stage(x3, y[remaining], np.arange(b), np.arange(b, len(remaining)))
        final = remaining[b:]
        # Frozen champion anchors the refinement from the smaller specialist blocks.
        pred[final] = expit(
            0.9 * logit(base[final].clip(1e-12, 1 - 1e-12))
            + 0.1 * logit(s3.clip(1e-9, 1 - 1e-9)).mean(axis=1)
        )
    return pred[query], calibrate(pred, y, kind, groups[-1], query)


def main():
    tr, te = (pd.read_csv(ROOT / "data" / f"{s}.csv") for s in ("train", "test"))
    full = pd.concat([tr, te], ignore_index=True)
    n = len(tr)
    folds = assign_time_folds(tr.step.to_numpy())
    y = full.isFraud.fillna(-1).to_numpy().astype(int)
    kind = full.type.to_numpy()
    base = np.r_[np.load(MODELS / "oof_v4_champion.npy"), np.load(MODELS / "test_v4_champion_pure.npy")]
    cols = [
        "hung_fwd_bn",
        "hung_bwd_bn",
        "hung_fwd_ratio",
        "hung_bwd_ratio",
        "ato_solo_score",
        "type_min_dist_clean_h",
        "orig_loeo_pt_cnt",
        "dest_loeo_pt_cnt",
        "amt_to_cot_max_loo",
    ]
    old = pl.read_parquet(ROOT / "data/features_v4_base.parquet", columns=cols).to_pandas()
    wallet = compute_v5_addons(full, old)
    static = np.column_stack([old, wallet, full.amount, logit(base.clip(1e-12, 1 - 1e-12))]).astype(
        "float32"
    )
    static = np.nan_to_num(static, nan=0, posinf=1e8, neginf=-1e8)
    rep = np.empty((len(full), 7), np.float32)
    raw, oof = base[:n].copy(), base[:n].copy()
    audit = np.tile(base[:n], (2, 1))
    for fold in np.unique(folds):
        ix = np.flatnonzero(folds == fold)
        part = full.iloc[ix]
        rep[ix] = soft_graph(part, base[ix])
        x = np.column_stack([static[ix], rep[ix]])
        blocks = np.array_split(np.unique(part.step), 5)
        rows = [np.flatnonzero(part.step.isin(block)) for block in blocks]
        local_audit = audit[:, ix].copy()
        for i, target in enumerate(rows):
            groups = [rows[(i + j) % 5] for j in range(1, 5)]
            raw[ix[target]], oof[ix[target]] = refine(
                x, y[ix], kind[ix], base[ix], groups, target, local_audit
            )
        audit[:, ix] = local_audit
        report(f"v5 fold {fold}", y[ix], oof[ix])
    report("S1 without direct reputation", y[:n], audit[0])
    report("S1 with direct reputation", y[:n], audit[1])
    report("v4", y[:n], base[:n])
    report("specialists", y[:n], raw)
    report("tail aligned", y[:n], oof)
    np.save(MODELS / "oof_v5_candidate.npy", oof)
    # Train each deployment stage on a separate time block of frozen OOF features.
    # For production the full unlabeled timeline is available to all stages.
    query = np.arange(n, len(full))
    rep = soft_graph(full, base)
    x = np.column_stack([static, rep])
    groups = [np.flatnonzero(tr.step.isin(block)) for block in np.array_split(np.unique(tr.step), 4)]
    _, test = refine(x, y, kind, base, groups, query)
    write_candidate(te, test, "v5_candidate")


def write_candidate(te, test, name):
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    assert (
        np.array_equal(sample.id, te.id)
        and np.isfinite(test).all()
        and ((0 <= test) & (test <= 1)).all()
    )
    np.save(MODELS / f"test_{name}.npy", test)
    sample["isFraud"] = test
    sample.to_csv(ROOT / f"submissions/submission_{name}.csv", index=False)


def tail_only():
    tr = pd.read_csv(ROOT / "data/train.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    folds = assign_time_folds(tr.step.to_numpy())
    base = np.r_[np.load(MODELS / "oof_v4_champion.npy"), np.load(MODELS / "test_v4_champion_pure.npy")]
    kind = np.r_[tr.type.to_numpy(), te.type.to_numpy()]
    y = np.r_[tr.isFraud.to_numpy(), np.full(len(te), -1)]
    n = len(tr)
    oof = base[:n].copy()
    for f in np.unique(folds):
        ix = np.flatnonzero(folds == f)
        hours = tr.step.to_numpy()[ix]
        for block in np.array_split(np.unique(hours), 5):
            valid = np.isin(hours, block)
            oof[ix[valid]] = calibrate(base, y, kind, ix[~valid], ix[valid])
    test = calibrate(base, y, kind, np.arange(n), np.arange(n, len(base)))
    assert np.array_equal(oof[base[:n] >= CUT], base[:n][base[:n] >= CUT])
    report("v4", y[:n], base[:n])
    report("v4 with tail alignment only", y[:n], oof)
    np.save(MODELS / "oof_v5_tail_only.npy", oof)
    write_candidate(te, test, "v5_tail_only")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tail-only", action="store_true", help="Evaluate calibration directly on frozen v4."
    )
    if parser.parse_args().tail_only:
        tail_only()
    else:
        main()
