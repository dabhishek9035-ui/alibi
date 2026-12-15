"""v5 add-on features (label-free): wallet net-flow / funding features and 2-sum split/merge pass-through matching."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import polars as pl

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _wallet_features(steps, types, amts, origs, dests):
    """Customer wallet events: inflow = CASH_IN (orig side) + TRANSFER received (dest side);
    outflow = CASH_OUT / TRANSFER / PAYMENT (orig side). Agents/merchants (dest of CASH_*/PAYMENT/DEBIT) ignored."""
    n = len(steps)
    is_ci = types == 'CASH_IN'
    is_tr = types == 'TRANSFER'
    is_out = np.isin(types, ['CASH_OUT', 'TRANSFER', 'PAYMENT'])

    ev_acct = np.concatenate([origs[is_ci], dests[is_tr], origs[is_out]]).astype(np.int64)
    ev_step = np.concatenate([steps[is_ci], steps[is_tr], steps[is_out]]).astype(np.int64)
    ev_in = np.concatenate([amts[is_ci], amts[is_tr], np.zeros(is_out.sum())])
    ev_out = np.concatenate([np.zeros(is_ci.sum()), np.zeros(is_tr.sum()), amts[is_out]])

    order = np.lexsort((ev_step, ev_acct))
    ea, es, ei, eo = ev_acct[order], ev_step[order], ev_in[order], ev_out[order]
    keys = ea * 10000 + es
    cs_in = np.concatenate(([0.0], np.cumsum(ei)))
    cs_out = np.concatenate(([0.0], np.cumsum(eo)))

    q_acct = origs.astype(np.int64)
    q_step = steps.astype(np.int64)
    acct_lo = np.searchsorted(keys, q_acct * 10000 - 1, side='right')
    before = np.searchsorted(keys, q_acct * 10000 + q_step, side='left')  # strictly earlier steps

    def win_sum(cs, w):
        lo = np.searchsorted(keys, q_acct * 10000 + (q_step - w), side='left')
        return cs[before] - cs[lo]

    out = {}
    for w in (24, 72, 168):
        i_w = win_sum(cs_in, w)
        o_w = win_sum(cs_out, w)
        out[f'wal_in_b{w}'] = i_w
        out[f'wal_net_b{w}'] = i_w - o_w
        out[f'wal_deficit_b{w}'] = np.maximum(0, amts + o_w - i_w)
        out[f'wal_amt_to_in_b{w}'] = amts / (i_w + 1.0)
    cum_in = cs_in[before] - cs_in[acct_lo]
    cum_out = cs_out[before] - cs_out[acct_lo]
    bal = cum_in - cum_out
    out['wal_bal_proxy'] = bal
    out['wal_amt_to_bal'] = amts / (np.maximum(bal, 0.0) + 1.0)
    out['wal_amt_minus_bal'] = amts - bal

    cash_in_event = order < is_ci.sum()
    for name, mask in [('in', ei > 0), ('cash_in', cash_in_event)]:
        idx = np.flatnonzero(mask)
        hours = np.full(n, 999)
        amount = np.zeros(n)
        if len(idx):
            pos = np.searchsorted(keys[idx], q_acct * 10000 + q_step) - 1
            last = idx[np.maximum(pos, 0)]
            valid = (pos >= 0) & (ea[last] == q_acct)
            hours[valid] = q_step[valid] - es[last[valid]]
            amount[valid] = ei[last[valid]]
        out[f'wal_h_since_{name}'] = hours
        out[f'wal_amt_to_last_{name}'] = amts / (amount + 1.0)

    # Forward replenishment (inflow in next 24h) - victims often get topped up / mules don't
    after = np.searchsorted(keys, q_acct * 10000 + q_step, side='right')
    hi24 = np.searchsorted(keys, q_acct * 10000 + (q_step + 24), side='right')
    out['wal_in_f24'] = cs_in[hi24] - cs_in[after]
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def _split_merge_features(steps, types, amts, origs, dests):
    n = len(steps)
    rid = np.arange(n)
    incoming = types == 'TRANSFER'
    outgoing = types == 'CASH_OUT'
    ins = pd.DataFrame({'in_rid': rid[incoming], 'acct': dests[incoming], 'in_step': steps[incoming], 'in_amt': amts[incoming]})
    outs = pd.DataFrame({'out_rid': rid[outgoing], 'acct': origs[outgoing], 'out_step': steps[outgoing], 'out_amt': amts[outgoing]})
    ins['bucket'] = ins.in_step // 12
    outs['bucket'] = outs.out_step // 12
    candidates = pd.concat([ins, ins.assign(bucket=ins.bucket + 1)]).merge(outs, on=['acct', 'bucket'])
    c = candidates[candidates.out_step.sub(candidates.in_step).between(0, 12)]

    split_in = np.zeros(n, np.float32)   # in tx explained by two outs summing to ~94%
    split_out = np.zeros(n, np.float32)  # out tx part of such a split
    merge_out = np.zeros(n, np.float32)  # out tx explained by two ins
    merge_in = np.zeros(n, np.float32)

    # 1-to-2 splits
    a = c[['in_rid', 'in_amt', 'out_rid', 'out_amt']]
    pair = a.merge(a, on=['in_rid', 'in_amt'], suffixes=('_1', '_2'))
    pair = pair[pair.out_rid_1 < pair.out_rid_2]
    r = (pair.out_amt_1 + pair.out_amt_2) / pair.in_amt
    pair = pair[(r >= 0.85) & (r <= 1.005)]
    split_in[pair.in_rid.values] = 1.0
    split_out[pair.out_rid_1.values] = 1.0
    split_out[pair.out_rid_2.values] = 1.0

    # 2-to-1 merges
    b = c[['out_rid', 'out_amt', 'in_rid', 'in_amt']]
    pair2 = b.merge(b, on=['out_rid', 'out_amt'], suffixes=('_1', '_2'))
    pair2 = pair2[pair2.in_rid_1 < pair2.in_rid_2]
    r2 = pair2.out_amt / (pair2.in_amt_1 + pair2.in_amt_2)
    pair2 = pair2[(r2 >= 0.85) & (r2 <= 1.005)]
    merge_out[pair2.out_rid.values] = 1.0
    merge_in[pair2.in_rid_1.values] = 1.0
    merge_in[pair2.in_rid_2.values] = 1.0
    return {'pt_split_in': split_in, 'pt_split_out': split_out, 'pt_merge_in': merge_in, 'pt_merge_out': merge_out}


def compute_v5_addons(df_full: pd.DataFrame, X_v4: pd.DataFrame) -> pd.DataFrame:
    steps = df_full['step'].values.astype(np.int64)
    types = df_full['type'].values
    amts = df_full['amount'].values.astype(np.float64)
    origs = df_full['nameOrig'].values.astype(np.int64)
    dests = df_full['nameDest'].values.astype(np.int64)

    feats = _wallet_features(steps, types, amts, origs, dests)
    feats.update(_split_merge_features(steps, types, amts, origs, dests))
    add = pd.DataFrame(feats)
    hung_any = (X_v4['hung_fwd_bn'].values == 1) | (X_v4['hung_bwd_bn'].values == 1)
    add['pt_split_merge_unhung'] = ((add[['pt_split_in', 'pt_split_out', 'pt_merge_in', 'pt_merge_out']].max(axis=1).values > 0) & ~hung_any).astype(np.float32)
    return add


def main():
    t0 = time.time()
    tr = pd.read_csv(f"{DATA_DIR}/train.csv")
    te = pd.read_csv(f"{DATA_DIR}/test.csv")
    cols = ['step', 'type', 'amount', 'nameOrig', 'nameDest']
    full = pd.concat([tr[cols], te[cols]], ignore_index=True)
    base = pl.scan_parquet(DATA_DIR / "features_v4_base.parquet")
    links = base.select("hung_fwd_bn", "hung_bwd_bn").collect().to_pandas()
    add = compute_v5_addons(full, links)
    target = DATA_DIR / "features_v5_base.parquet"
    temporary = target.with_suffix(".tmp.parquet")
    combined = pl.concat([base, pl.from_pandas(add).lazy()], how="horizontal")
    combined.sink_parquet(temporary)
    temporary.replace(target)
    print(f"Added {add.shape[1]} columns to {len(full)} rows in {time.time()-t0:.1f}s", flush=True)

    y = tr['isFraud'].values
    n = len(tr)
    for c in add.columns:
        v = add[c].values[:n]
        print(f"  {c:24s} pos_med={np.median(v[y==1]):10.3f} neg_med={np.median(v[y==0]):10.3f} nonzero_pos={np.mean(v[y==1]!=0):.3f} nonzero_neg={np.mean(v[y==0]!=0):.3f}")


if __name__ == '__main__':
    main()
