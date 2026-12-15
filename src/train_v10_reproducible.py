"""Train and replay a standalone v10 batch fraud model from train.csv and test.csv.

Usage: python src/train_v10_reproducible.py
Use --output-dir DIR for an independent replay. Each output directory receives
a LightGBM model, its input/recipe manifest and the checked submission CSV.
"""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["POLARS_MAX_THREADS"] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from features_v2 import build_forensic_features_v2
from features_v4 import compute_v3_v4_addons

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ["step", "type", "amount", "nameOrig", "nameDest"]
BLOCK = 72
LOOKBACK = 144
VALID_START = 288
ROUNDS = 600
PARAMS = dict(objective="binary", learning_rate=.045, max_depth=6, num_leaves=31,
              min_data_in_leaf=60, lambda_l2=5., seed=1010, deterministic=True,
              force_col_wise=True, num_threads=4, verbosity=-1)


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_matrix(frame, scratch):
    """Compute each completed 72h batch using at most two earlier raw batches."""
    hours = frame.step.to_numpy()
    matrix = None
    for start in range(0, int(hours.max()) + 1, BLOCK):
        rows = np.flatnonzero((hours >= start - LOOKBACK) & (hours < start + BLOCK))
        block = frame.iloc[rows].reset_index(drop=True)
        features, _ = build_forensic_features_v2(block, verbose=False)
        features, _ = compute_v3_v4_addons(block, features, verbose=False)
        features.drop(columns=["dist_sim_start", "dist_sim_end"], inplace=True)
        if matrix is None:
            names = features.columns.tolist()
            matrix = np.memmap(scratch, dtype="float32", mode="w+", shape=(len(frame), len(names)))
        assert features.columns.tolist() == names
        active = hours[rows] >= start
        values = features.loc[active].to_numpy(dtype="float32")
        if np.isinf(values).any():
            raise ValueError("Infinite batch feature")
        matrix[rows[active]] = values
        print(f"Built transaction features through step {start + BLOCK - 1}", flush=True)
    return matrix, names


def history(query, known):
    """Shrunk rates for customer roles. Only previously released labels may enter."""
    if not known.empty and known.step.max() >= query.step.min():
        raise ValueError("Label history overlaps the prediction period")
    rate = (known.isFraud.sum() + .5) / (len(known) + 1)
    features = {}
    for label, group, account in [
        ("sender", known, "nameOrig"),
        ("receiver", known.loc[known.type.eq("TRANSFER")], "nameDest"),
    ]:
        agg = group.groupby(account).isFraud.agg(["size","sum"])
        for side in ["nameOrig","nameDest"]:
            counts = query[side].map(agg["size"]).fillna(0).to_numpy()
            positives = query[side].map(agg["sum"]).fillna(0).to_numpy()
            features[f"{label}_{side}_prior_count"] = np.log1p(counts)
            features[f"{label}_{side}_prior_rate"] = (positives + 20 * rate) / (counts + 20)
    return pd.DataFrame(features,index=query.index)


def train(train_df, matrix, names):
    # Cross-fit history in chronological batches, including during the final refit.
    history_parts = []
    for _, block in train_df.groupby(train_df.step // BLOCK, sort=True):
        known = train_df.loc[train_df.step < block.step.min()]
        history_parts.append(history(block, known))
    prior = pd.concat(history_parts).loc[train_df.index]
    x = np.column_stack([matrix[train_df.index], prior.to_numpy(dtype="float32")])
    dataset = lgb.Dataset(x, label=train_df.isFraud, feature_name=names + list(prior))
    return lgb.train(PARAMS, dataset, num_boost_round=ROUNDS)


def predict(model, matrix, rows, known):
    prior = history(rows, known)
    x = np.column_stack([matrix[rows.index],prior.to_numpy(dtype="float32")])
    return model.predict(x, num_threads=4)


def metrics(y, p):
    n = np.sort(p[y==0])
    pos = p[y==1]
    ties = (np.searchsorted(n,pos,side="right") - np.searchsorted(n,pos)).sum()
    wrong = (len(n)-np.searchsorted(n,pos,side="right")).sum()
    return dict(rows=len(y), positives=int(y.sum()), inversions=int(wrong), ties=int(ties),
                roc_auc=float(roc_auc_score(y,p)), average_precision=float(average_precision_score(y,p)))


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    paths = {s: ROOT/"data"/(s+".csv") for s in ["train","test","sample_submission"]}
    tr,te,sample = (pd.read_csv(p) for p in paths.values())
    assert tr.step.min()==0 and tr.step.max()==503 and te.step.min()==504 and te.step.max()==719
    assert tr.isFraud.isin([0,1]).all() and te.id.is_unique and te.id.equals(sample.id)
    assert list(sample)==["id","isFraud"]
    raw = pd.concat([tr[INPUTS],te[INPUTS]], ignore_index=True)
    assert not raw.isna().any().any()
    with TemporaryDirectory() as tmp:
        matrix,names = build_matrix(raw,Path(tmp)/"raw.f32")
        past = tr[tr.step<VALID_START]
        valid = tr[tr.step>=VALID_START]
        model = train(past,matrix,names)
        p = predict(model,matrix,valid,past)
        report = {"pooled":metrics(valid.isFraud.to_numpy(),p)}
        for start in range(VALID_START,504,BLOCK):
            mask = valid.step.between(start,start+BLOCK-1)
            report[str(start)] = metrics(valid.isFraud[mask].to_numpy(),p[mask])
        print("Validation",json.dumps(report),flush=True)
        model = train(tr,matrix,names)
        query = raw.iloc[len(tr):]
        scores = predict(model,matrix,query,tr)
        model_path = out/"v10_trained_model.txt"
        model.save_model(str(model_path))
        reloaded = lgb.Booster(model_file=str(model_path))
        np.testing.assert_array_equal(scores,predict(reloaded,matrix,query,tr))
        del matrix
    assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
    path = out/"submission_v10_trained.csv"
    sample.assign(isFraud=scores).to_csv(path,index=False)
    saved = pd.read_csv(path,float_precision="round_trip")
    assert saved.id.equals(te.id) and list(saved)==list(sample)
    np.testing.assert_array_equal(saved.isFraud,scores)
    audit = dict(validation=report, lightgbm_parameters=PARAMS, rounds=ROUNDS,
                 features=model.feature_name(), batch_hours=BLOCK, lookback_hours=LOOKBACK,
                 validation_start=VALID_START, python=platform.python_version(),
                 dependencies={k:version(k) for k in ["numpy","pandas","polars","scipy","lightgbm","scikit-learn"]},
                 inputs={k:sha(v) for k,v in paths.items()},
                 source={f:sha(ROOT/"src"/f) for f in ["features_v2.py","features_v4.py","train_v10_reproducible.py"]},
                 model_sha256=sha(model_path),submission_sha256=sha(path),submission_rows=len(scores))
    (out/"v10_training_manifest.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print("Verified",path,audit["submission_sha256"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"submissions"/"v10_trained")
    run(parser.parse_args().output_dir)
