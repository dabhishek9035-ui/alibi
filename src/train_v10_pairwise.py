"""Train a regularized pairwise ranking layer on frozen v5 out-of-fold scores.

Run python src/train_v10_pairwise.py. Transaction context is batch/transductive,
as in v5. Only earlier labels enter the ranking model for each evaluation period.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from train_v10 import personal_neighbors
from train_v10_reproducible import metrics

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
M = ROOT / "models"
OUT = ROOT / "models" / "v10_pairwise"
RIDGE = .12
# Bound the learned change in log odds in either direction.
MAX_SHIFT = 1.0
WINDOWS = ((144, 288), (288, 504))


def inputs(tr, te):
    f = pd.concat([tr.drop(columns="isFraud"), te], ignore_index=True)
    baseline = pd.read_csv(ROOT / "submission_v5.csv",float_precision="round_trip")
    assert te.id.equals(baseline.id) and te.id.is_unique
    assert np.array_equal(baseline.isFraud,np.load(M/"test_v5_champion_horizon.npy").round(8))
    p = np.r_[np.load(M/"oof_v5_champion.npy"),baseline.isFraud.to_numpy()]
    ratio_cols = {"amt_to_cot_med":3, "amt_to_cot_max_loo":2, "type_min_dist_clean_h":3,
                  "orig_loeo_pt_eps":1, "dest_loeo_pt_eps":1, "mule_w48_comp_cnt":1,
                  "cust_f24_replenish_ratio":2, "amt_to_cust_in_b72":2}
    cols = [*ratio_cols,"orig_cash_agent_conc","is_new_pair_24h","hung_bwd_bn","hung_fwd_bn","amount"]
    old = pl.read_parquet(D/"features_v5_champ.parquet",columns=cols).to_pandas()
    np.testing.assert_allclose(old.amount,f.amount,rtol=1e-6)
    feat = {c: np.tanh(np.log1p(old[c].clip(lower=0))/scale) for c,scale in ratio_cols.items()}
    for c in ["orig_cash_agent_conc","is_new_pair_24h","hung_bwd_bn","hung_fwd_bn"]:
        feat[c] = old[c].clip(lower=0,upper=1)
    neighbor = personal_neighbors(f)
    feat["personal_density"] = np.sqrt(np.maximum(neighbor[:,1],0))
    feat["nearest_routine"] = np.exp(-np.maximum(neighbor[:,2],0)/2) * (neighbor[:,2]>=0)
    feat["amount_tail"] = 1-np.clip(neighbor[:,6],0,1)
    feat["familiar_party"] = (neighbor[:,4]>=0).astype(float)
    # Type interactions allow a given gap in the customer's routine to mean different
    # things for withdrawals, transfers and payments. No account IDs enter the model.
    columns = {}
    for tp in ("CASH_OUT","TRANSFER","PAYMENT"):
        active = f.type.eq(tp).to_numpy()
        columns[tp] = active
        for name, values in feat.items():
            columns[f"{tp}_{name}"] = np.asarray(values)*active
    x = np.column_stack(list(columns.values())).astype("float32")
    assert np.isfinite(x).all() and np.isfinite(p).all()
    return x, list(columns), p


def fit(x, p, y):
    """Stratify by score margin, compensating for sampling within each stratum."""
    rng = np.random.default_rng(1024)
    l = logit(np.clip(p,1e-12,1-1e-12))
    neg = np.flatnonzero((y==0)&(p>0))
    neg = neg[np.argsort(l[neg],kind="stable")]
    negative_logits = l[neg]
    pos_ids,neg_ids,weights = [],[],[]
    for i in np.flatnonzero(y==1):
        bounds = np.searchsorted(negative_logits,l[i]+np.array([-12,-8,-4,-2,-1,0,1,2,4,8,12]))
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            count = hi-lo
            if not count:
                continue
            k = min(16,count)
            chosen = rng.choice(count,size=k,replace=False)
            pos_ids.extend([i]*k)
            neg_ids.extend(neg[lo+chosen])
            # Limit the influence of a single dense stratum for an anomalous positive.
            weights.extend([min(count,1000)/k]*k)
    a,b = np.array(pos_ids), np.array(neg_ids)
    delta = (x[a]-x[b]).astype("float64")
    start = l[a]-l[b]
    weights = np.asarray(weights)
    weights /= np.sum(weights*expit(-start))
    def objective(coef):
        margin = start + delta@coef
        loss = weights@np.logaddexp(0,-margin) + RIDGE*(coef@coef)/2
        grad = -delta.T@(weights*expit(-margin)) + RIDGE*coef
        return loss,grad
    result = minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,
                      options={"ftol":1e-11,"maxiter":200})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def predict(x,p,w):
    out = p.copy()
    m = (p>0)&(p<1)
    out[m] = expit(logit(p[m])+np.clip(x[m]@w,-MAX_SHIFT,MAX_SHIFT))
    return out


def main():
    tr,te = (pd.read_csv(D/f"{s}.csv") for s in ("train","test"))
    x, names, p = inputs(tr,te)
    y = tr.isFraud.to_numpy()
    step = tr.step.to_numpy()
    result = {}
    out = p[:len(tr)].copy()
    passing = True
    for lo,hi in WINDOWS:
        train = np.flatnonzero(step<lo)
        val = np.flatnonzero((step>=lo)&(step<hi))
        w = fit(x[train],p[train],y[train])
        out[val] = predict(x[val],p[val],w)
        b,c = (metrics(y[val],s[val]) for s in (p,out))
        passing &= c["roc_auc"]>b["roc_auc"] and c["average_precision"]>=b["average_precision"]
        result[str(lo)] = {"baseline":b,"challenger":c}
        print(lo,hi,result[str(lo)],flush=True)
    valid = np.flatnonzero(step>=WINDOWS[0][0])
    result["pooled"] = {name:metrics(y[valid],s[valid]) for name,s in [("v5",p),("challenger",out)]}
    result["passed_both_windows"] = bool(passing)
    print("Pooled",result["pooled"],"pass",passing,flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"evaluation.npz",id=tr.id.to_numpy()[valid],probability=out[valid])
    w = fit(x[:len(tr)],p[:len(tr)],y)
    np.savez(OUT/"model.npz",features=np.array(names),coefficients=w)
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/"validation.json").write_text(json.dumps(result,indent=2))
    if passing:
        s = predict(x[len(tr):],p[len(tr):],w)
        sample = pd.read_csv(D/"sample_submission.csv")
        assert sample.id.equals(te.id) and np.isfinite(s).all() and ((s>=0)&(s<=1)).all()
        dest = ROOT/"submissions/submission_v10_pairwise.csv"
        sample.assign(isFraud=s).to_csv(dest,index=False)
        check = pd.read_csv(dest,float_precision="round_trip")
        assert list(check)==list(sample) and check.id.equals(te.id)
        np.testing.assert_array_equal(check.isFraud,s)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
