"""Forward-tested lower-tail ranking adjustment on the submitted v4 horizon baseline."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from validation import assign_time_folds

ROOT = Path(__file__).resolve().parents[1]
CUT = .03
TYPES = ['TRANSFER', 'CASH_OUT']


def features(past, block, prob):
    """Use labels from completed blocks and distant high-confidence events in this block."""
    assert past.empty or past.step.max() < block.step.min()
    cols = ['type', 'nameOrig', 'nameDest']
    pair = past.groupby(cols).isFraud.agg(['sum', 'count'])
    lookup = pair.reindex(pd.MultiIndex.from_frame(block[cols])).fillna(0)
    clean = (lookup['sum'].eq(0) & lookup['count'].ge(2)).to_numpy()
    flagged = lookup['sum'].gt(0).to_numpy()
    mule = np.where(block.type.eq('TRANSFER'), block.nameDest, block.nameOrig)
    known = pd.DataFrame({'account': mule, 'step': block.step.to_numpy()})
    hits = known[block.type.isin(TYPES).to_numpy() & (prob > .95)].groupby('account').step.agg(['min','max'])
    times = hits.reindex(mule)
    distant = (times['min'].to_numpy() < known.step.to_numpy()-30) | (times['max'].to_numpy() > known.step.to_numpy()+30)
    direction = np.select([block.type.eq('TRANSFER'), block.type.eq('CASH_OUT')], [1,-1])
    return np.column_stack([direction, distant, flagged, -clean.astype(int)])


def prepare(p, f, kind, steps):
    active = np.isin(kind, TYPES) & (p > 0) & (p < CUT) & (steps <= steps.max()-24)
    return p, f, active


def apply(data, weights):
    base, f, active = data
    p = base.copy()
    x = base[active]
    factor = np.exp2(np.sum(f[active] * weights, axis=1))
    # Multiply odds on [0, CUT] so both endpoints stay fixed.
    p[active] = x * factor / (1 + (factor - 1) * x / CUT)
    return p


def loss(y, p):
    pos = np.sort(p[y == 1])
    neg = p[y == 0]
    return (np.searchsorted(pos, neg).sum() + np.searchsorted(pos, neg, side='right').sum()) / 2


def summarize(y, base, candidate):
    print('pair loss', loss(y,base), '->',loss(y,candidate), 'ROC',
          format(roc_auc_score(y,base),'.10f'),'->',format(roc_auc_score(y,candidate),'.10f'),
          'AP',format(average_precision_score(y,base),'.9f'),'->',
          format(average_precision_score(y,candidate),'.9f'),flush=True)


def main():
    tr, te = (pd.read_csv(ROOT/'data'/f'{name}.csv') for name in ['train','test'])
    folds = assign_time_folds(tr.step.to_numpy())
    base = np.load(ROOT/'models/oof_v4_champion.npy')
    y = tr.isFraud.to_numpy()
    # The identity is first. Each adjustment is bounded and directed by its evidence.
    grid = np.array(list(product((0,.25,.5), (0,1,2), (0,1,2), (0,1,2))))
    from train_v5 import calibrate
    history = []
    calibrated = base.copy()
    pred = base.copy()
    for k in range(5):
        ix = np.flatnonzero(folds == k)
        block = tr.iloc[ix]
        f = features(tr.loc[folds < k], block, base[ix])
        data = prepare(base[ix], f, block.type, block.step.to_numpy())
        if history:
            c = calibrate(base,y,tr.type.to_numpy(),np.flatnonzero(folds < k),ix)
            calibrated[ix] = c
            print('Forward calibration block',k)
            summarize(y[ix],base[ix],calibrated[ix])
            weights = select(grid, history)
            pred[ix] = apply(data,weights)
            print('Forward block',k,'weights',weights)
            summarize(y[ix],base[ix],pred[ix])
        # Scores outside the tail cannot trade rank with a changed score.
        low = (base[ix] > 0) & (base[ix] < CUT)
        small = tuple(v[low] for v in data)
        target = y[ix][low]
        baseline_loss = loss(target,small[0])
        history.append(np.array([(loss(target,apply(small,w))-baseline_loss)/max(1,baseline_loss)
                                 for w in grid]))
    valid = folds > 0
    print('Pooled forward blocks')
    summarize(y[valid], base[valid], pred[valid])
    print('Calibration only, pooled forward blocks')
    summarize(y[valid],base[valid],calibrated[valid])
    champ = pd.read_csv(ROOT/'submission_v4.csv',float_precision='round_trip')
    sample = pd.read_csv(ROOT/'data/sample_submission.csv')
    assert champ.id.equals(te.id) and champ.id.equals(sample.id) and champ.id.is_unique
    p = champ.isFraud.to_numpy().copy()
    np.testing.assert_array_equal(p,np.load(ROOT/'models/test_v4_champion_horizon.npy').round(8))
    eligible = te.type.isin(TYPES).to_numpy() & (p < CUT) & (p > 0)
    combined = np.r_[base,p]
    c = calibrate(combined, np.r_[y,np.full(len(p),-1)], np.r_[tr.type,te.type],
                  np.arange(len(y)),np.arange(len(y),len(combined)))
    candidate = np.where(eligible,c,p)
    if loss(y[valid],calibrated[valid]) >= loss(y[valid],base[valid]):
        raise RuntimeError("Calibration did not improve pooled forward ranking.")
    np.testing.assert_array_equal(candidate[~eligible],p[~eligible])
    assert np.isfinite(candidate).all() and ((candidate>=0)&(candidate<=1)).all()
    path = ROOT/'submissions/submission_v6_horizon.csv'
    champ.assign(isFraud=candidate).to_csv(path,index=False)
    check = pd.read_csv(path,float_precision='round_trip')
    assert list(check)==list(sample) and check.id.equals(sample.id)
    np.testing.assert_array_equal(check.isFraud,candidate)
    print('Changed test rows',np.count_nonzero(p!=candidate),'total',len(p))
    np.save(ROOT/'models/oof_v6_forward.npy',calibrated)


def select(grid, history):
    # Average relative tail loss over earlier time blocks and penalize large odds shifts.
    score = np.mean(history,axis=0) + .002 * np.square(grid).sum(axis=1)
    return grid[np.argmin(score)]


if __name__ == '__main__':
    main()
