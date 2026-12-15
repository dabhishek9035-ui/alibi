"""Build the last-slot v10 candidate from scored v5 and audit local submission files."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from validation import assign_time_folds

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUT = ROOT / "submissions"
FINAL = "submission_v10_final.csv"
# These are observations from supplied screenshots, not estimates.
PUBLIC = {
    "submission_v5.csv": "0.9999968371", "submission_v5_pure.csv": "0.9999968371",
    "submission_v4.csv": "0.9999968088", "submission_v6_horizon.csv": "0.9999967947",
    "submission_v5_candidate.csv": "0.9999965966", "submission_v10.csv": "0.9999962428",
    "submission_v6.csv": "0.9999958819", "submission_v7.csv": "0.9999958324",
    "submission_v3.csv": "0.9999951390", "submission_champion_pure.csv": "0.9999921247",
    "submission_lgb_v2.csv": "0.9999727940",
}


def array(name):
    return np.load(MODELS / (name + ".npy"))


def read_submission(file, test, sample):
    frame = pd.read_csv(file, float_precision="round_trip")
    assert list(frame) == list(sample) == ["id", "isFraud"]
    assert frame.id.is_unique and frame.id.equals(sample.id) and frame.id.equals(test.id)
    p = frame.isFraud.to_numpy()
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert (p[test.type.isin(["CASH_IN", "DEBIT"])] == 0).all()
    return p


def pairs(frame):
    """One-to-one compatibility before using either endpoint's score or label."""
    def leg(kind, account):
        sub = frame.loc[frame.type.eq(kind), [account, "step", "amount"]].rename(columns={account: "wallet"})
        return sub.assign(row=sub.index, bucket=sub.step // 24)
    incoming = leg("TRANSFER", "nameDest")
    outgoing = leg("CASH_OUT", "nameOrig")
    windows = pd.concat([incoming, incoming.assign(bucket=incoming.bucket + 1)])
    edges = windows.merge(outgoing, on=["wallet", "bucket"], suffixes=("_in", "_out"))
    eligible = (edges.step_out - edges.step_in).between(0,24) & (
        edges.amount_out / edges.amount_in).between(.895,1.005)
    e = edges[eligible]
    return e[~e.row_in.duplicated(keep=False) & ~e.row_out.duplicated(keep=False)]


def adjust(base, v4, links, known_y, cutoff, stop):
    e = links[links.step_out.between(cutoff, stop)]
    src, dst = e.row_in.to_numpy(), e.row_out.to_numpy()
    old = e.step_in.to_numpy() < cutoff
    # The label array ends at the training/test boundary. Only read completed blocks.
    reliable = np.minimum(base[src], v4[src]) >= .99
    reliable[old] = known_y[src[old]] == 1
    rows = dst[reliable & (base[dst] > 0) & (base[dst] < .99)]
    adjusted = base.copy()
    adjusted[rows] = np.round(np.minimum(3 * base[rows], np.sqrt(.99 * base[rows])), 8)
    return adjusted


def stats(y, p):
    pos = p[y == 1]
    neg = np.sort(p[y == 0])
    l = len(neg) - (np.searchsorted(neg,pos) + np.searchsorted(neg,pos,side="right")) / 2
    return dict(pair_loss=float(l.sum()),roc_auc=roc_auc_score(y,p),ap=average_precision_score(y,p))


def audit(tr, te, sample, base, oof, new_test):
    folds = assign_time_folds(tr.step.to_numpy())
    y = tr.isFraud.to_numpy()
    ids = tr.id.to_numpy()
    manifest = []
    for file in sorted([*ROOT.glob("submission*.csv"), *OUT.glob("submission*.csv")]):
        name = file.stem.removeprefix("submission").lstrip("_")
        p = read_submission(file,te,sample)
        valid = np.ones(len(y),bool)
        if name == "v10_final":
            expected, local = new_test,oof
        elif name == "v10":
            bundle = np.load(MODELS/"v10_forward.npz")
            w = bundle["weights"]
            assert w[-1] == 0
            valid = folds > 0
            np.testing.assert_array_equal(ids[valid],bundle["id"])
            expected = sum(wi*logit(array("test_"+v+"_champion_horizon").clip(1e-12,1-1e-12))
                           for wi,v in zip(w,["v4","v5","v6","v7"]))
            expected = np.where(te.type.isin(["CASH_OUT","TRANSFER","PAYMENT"]),expit(expected),0)
            local = bundle["pred"]
        elif name == "v6_horizon":
            from train_v5 import calibrate
            v4 = array("oof_v4_champion")
            h = read_submission(ROOT/"submission_v4.csv",te,sample)
            both = np.r_[v4,h]
            expected = calibrate(both,np.r_[y,np.full(len(te),-1)],np.r_[tr.type,te.type],
                                 np.arange(len(y)),np.arange(len(y),len(both)))
            valid = folds > 0
            local = array("oof_v6_forward")[valid]
        else:
            if name in ("champion_pure","champion_horizon"):
                test_model, train_model = name,"champion"
            elif name == "lgb_v2":
                test_model = train_model = "lgb_v2_uni"
            elif name in ("v5_tail_only","v5_candidate"):
                test_model = train_model = name
            else:
                version = name.split("_")[0] if name else "v7"
                train_model = version + ("_super" if version=="v3" else "_champion")
                test_model = train_model + ("_pure" if name.endswith("_pure") else "_horizon")
            expected, local = array("test_"+test_model), array("oof_"+train_model)
        # Exact serialization check at one of the repository's actual export precisions.
        direct = np.array_equal(p,expected)
        matched = direct or any(np.array_equal(p,expected.round(k)) for k in (8,12))
        if name=="v10" and not matched:
            matched = np.allclose(p,expected,rtol=2e-14,atol=1e-16)
        assert matched, str(file)
        manifest.append(dict(file=str(file.relative_to(ROOT)), public_score=PUBLIC.get(file.name,""),
                             scope="folds 1-4" if not valid.all() else "folds 0-4",
                             local_rows=int(valid.sum()), **stats(y[valid],local),
                             changed_vs_v5=int((p!=base).sum()),sha256=sha256(file.read_bytes()).hexdigest()))
    manifest.append(dict(file="submission.csv (earlier screenshot)", public_score="0.9999921247",
                         scope="Earlier upload; file identity unverified"))
    report = pd.DataFrame(manifest)
    report.to_csv(OUT/"v10_score_audit.csv",index=False)
    print(report.drop(columns=["sha256"]).to_string(index=False),flush=True)


def main():
    train, test, sample = (pd.read_csv(ROOT/"data"/(s+".csv")) for s in ["train","test","sample_submission"])
    champ = read_submission(ROOT/"submission_v5.csv",test,sample)
    np.testing.assert_array_equal(champ,array("test_v5_champion_horizon").round(8))
    n = len(train)
    base = np.r_[array("oof_v5_champion").round(8), champ]
    v4 = np.r_[array("oof_v4_champion").round(8),read_submission(ROOT/"submission_v4.csv",test,sample)]
    frame = pd.concat([train.drop(columns="isFraud"), test],ignore_index=True)
    links = pairs(frame)
    folds = assign_time_folds(train.step.to_numpy())
    y = train.isFraud.to_numpy()
    oof = base[:n].copy()
    for f in np.unique(folds):
        ix = np.flatnonzero(folds==f)
        hours = train.step.iloc[ix]
        oof[ix] = adjust(base,v4,links,y,hours.min(),hours.max())[ix]
        a,b = stats(y[ix],base[ix]), stats(y[ix],oof[ix])
        print("block",f,"changed",sum(oof[ix]!=base[ix]),"baseline",a,"candidate",b,flush=True)
    print("ALL",stats(y,base[:n]),stats(y,oof),flush=True)
    changed_train = base[:n] != oof
    print("Validation changed rows",int(changed_train.sum()),
          "baseline range",base[:n][changed_train].min(),base[:n][changed_train].max(),
          "fraud labels",int(y[changed_train].sum()), flush=True)
    predictions = adjust(base,v4,links,y,test.step.min(),test.step.max())[n:]
    changed = predictions!=champ
    assert changed.any() and (predictions[changed]>champ[changed]).all()
    assert test.type[changed].eq("CASH_OUT").all()
    print("Test changes",sum(changed),"from <.5",sum(changed & (champ<.5)),"cross .5",sum((champ<.5)&(predictions>=.5)))
    file = OUT/FINAL
    sample.assign(isFraud=predictions).to_csv(file,index=False)
    np.testing.assert_array_equal(read_submission(file,test,sample),predictions)
    audit(train,test,sample,champ,oof,predictions)


if __name__=="__main__":
    main()
