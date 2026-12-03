"""Read-only checks on the FI-2010 Etsin zip. Run with python -I. Reads text files from the zip; executes nothing from it."""
import sys, zipfile, io, json
import numpy as np
import pandas as pd

ZIP = sys.argv[1]
z = zipfile.ZipFile(ZIP)
names = z.namelist()
out = {}

def find(norm, kind, k):
    # kind 'Train' or 'Test'
    tag = {'ZScore': 'ZScore', 'DecPre': 'DecPre', 'MinMax': 'MinMax'}[norm]
    cands = [n for n in names if n.endswith(f'{kind}_Dst_NoAuction_{tag}_CF_{k}.txt')]
    assert len(cands) == 1, (norm, kind, k, cands)
    return cands[0]

def load(name):
    with z.open(name) as f:
        df = pd.read_csv(io.TextIOWrapper(f), sep=r'\s+', header=None, dtype=np.float64, engine='c')
    return df.values  # 149 x N

print('n entries', len(names))
print([n for n in names if n.endswith('.txt')][:5])

# 1. DecPre: stock blocks per file via jumps of level-1 ask price (row 0)
def blocks(a):
    p = a[0]
    r = np.abs(np.diff(p)) / np.maximum(np.abs(p[:-1]), 1e-12)
    idx = np.where(r > 0.15)[0]
    return idx

dec_test = {}
for k in range(1, 10):
    a = load(find('DecPre', 'Test', k))
    dec_test[k] = a
    b = blocks(a)
    print('DecPre Test CF', k, a.shape, 'jumps at', b.tolist(), 'block lengths', np.diff(np.r_[0, b + 1, a.shape[1]]).tolist(), 'first ask', a[0, np.r_[0, b + 1]].round(4).tolist())
a1 = load(find('DecPre', 'Train', 1))
b1 = blocks(a1)
print('DecPre Train CF1', a1.shape, 'blocks', np.diff(np.r_[0, b1 + 1, a1.shape[1]]).tolist(), 'first ask', a1[0, np.r_[0, b1 + 1]].round(4).tolist())

# per-day per-stock lengths
def split_blocks(a):
    b = blocks(a)
    edges = np.r_[0, b + 1, a.shape[1]]
    return [a[:, edges[i]:edges[i + 1]] for i in range(len(edges) - 1)]

day_blocks = {1: split_blocks(a1)}
for k in range(1, 10):
    day_blocks[k + 1] = split_blocks(dec_test[k])
nst = {d: len(v) for d, v in day_blocks.items()}
print('stocks per day', nst)
L = {d: [x.shape[1] for x in v] for d, v in day_blocks.items()}
print('per day per stock lengths', json.dumps(L))

# 2. Train_CF_9 equals stock-major concatenation of days 1..9 ?
a9 = load(find('DecPre', 'Train', 9))
print('DecPre Train CF9', a9.shape, 'sum days1-9', sum(sum(L[d]) for d in range(1, 10)))
rebuilt = np.concatenate([np.concatenate([day_blocks[d][s] for d in range(1, 10)], axis=1) for s in range(5)], axis=1) if all(nst[d] == 5 for d in range(1, 10)) else None
if rebuilt is not None and rebuilt.shape == a9.shape:
    print('Train_CF9 == stock-major concat of days 1-9 (DecPre, all 149 rows):', np.allclose(rebuilt, a9, atol=1e-9, rtol=0), 'max abs diff', float(np.max(np.abs(rebuilt - a9))))
else:
    print('rebuild shape mismatch', None if rebuilt is None else rebuilt.shape)

# 3. label recomputation from DecPre mid-price, per (day, stock) block
def mid(a):
    return (a[0] + a[2]) / 2.0  # ask1, bid1 per Ntakaris u1 ordering P_ask, V_ask, P_bid, V_bid
ks = [1, 2, 3, 5, 10]
agree = {k: [0, 0] for k in ks}; agree_end = {k: [0, 0] for k in ks}
for d in range(1, 11):
    for s, blk in enumerate(day_blocks[d]):
        m = mid(blk); n = len(m)
        for j, k in enumerate(ks):
            stored = blk[144 + j]
            lab = np.full(n, np.nan)
            cs = np.r_[0, np.cumsum(m)]
            for i in range(n - k):
                fut = (cs[i + k + 1] - cs[i + 1]) / k
                l = (fut - m[i]) / m[i]
                lab[i] = 1 if l >= 0.002 else (3 if l <= -0.002 else 2)
            ok = ~np.isnan(lab)
            agree[k][0] += int(np.sum(lab[ok] == stored[ok])); agree[k][1] += int(ok.sum())
            # last k samples of each block: label needs prices beyond block end
            tail = stored[n - k:]
            agree_end[k][0] += int(np.sum(tail == 2)); agree_end[k][1] += len(tail)
print('stored label vs recomputed (mean next k mid vs current, threshold 0.002) agreement:', {k: round(v[0] / v[1], 4) for k, v in agree.items()})
print('share stationary among last k samples of each day-stock block:', {k: round(v[0] / v[1], 4) for k, v in agree_end.items()})

# also try alternative: threshold as 0.002 percent? (relative 2e-5)
alt = {}
for k in [1, 10]:
    j = ks.index(k); a_ok = 0; tot = 0
    for d in range(1, 11):
        for blk in day_blocks[d]:
            m = mid(blk); n = len(m); cs = np.r_[0, np.cumsum(m)]
            fut = np.array([(cs[i + k + 1] - cs[i + 1]) / k for i in range(n - k)])
            l = (fut - m[:n - k]) / m[:n - k]
            for th in [2e-5, 2e-4, 2e-3]:
                lab = np.where(l >= th, 1, np.where(l <= -th, 3, 2))
                alt.setdefault((k, th), [0, 0])
                alt[(k, th)][0] += int(np.sum(lab == blk[144 + j][:n - k])); alt[(k, th)][1] += n - k
print('agreement by threshold:', {f'k={k} th={th}': round(v[0] / v[1], 4) for (k, th), v in alt.items()})

# 4. Z-score files: train statistics
for k in [1, 7]:
    tr = load(find('ZScore', 'Train', k)); te = load(find('ZScore', 'Test', k))
    f = tr[:144]
    print(f'ZScore CF{k} train shape', tr.shape, 'test', te.shape)
    print('  train feature means |max|', float(np.max(np.abs(f.mean(1)))), 'std range', float(f.std(1)[f.std(1) > 0].min()), float(f.std(1).max()))
    print('  test feature means |max| (40 book features)', float(np.max(np.abs(te[:40].mean(1)))))
    const = np.where(f.std(1) == 0)[0]
    print('  constant features in train (0-based):', const.tolist())
    if k == 7:
        tes = [te] + [load(find('ZScore', 'Test', kk)) for kk in (8, 9)]
        y_te = np.hstack([t[144:149] for t in tes])
        y_tr = tr[144:149]
        from collections import Counter
        for j, kk in enumerate(ks):
            ytr = y_tr[j]; yte = y_te[j]
            maj = Counter(ytr).most_common(1)[0][0]
            pred = np.full_like(yte, maj)
            # macro F1 of constant predictor
            f1s = []
            for c in (1, 2, 3):
                tp = np.sum((pred == c) & (yte == c)); fp = np.sum((pred == c) & (yte != c)); fn = np.sum((pred != c) & (yte == c))
                p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
                f1s.append(2 * p * r / (p + r) if p + r else 0)
            shares_te = {c: round(float(np.mean(yte == c)), 4) for c in (1, 2, 3)}
            shares_tr = {c: round(float(np.mean(ytr == c)), 4) for c in (1, 2, 3)}
            print(f'  Setup2 label row k={kk}: train shares {shares_tr} test shares {shares_te} majority class {maj} acc {np.mean(pred == yte):.4f} macroF1 {np.mean(f1s):.4f}')
        print('  test sample counts', [t.shape[1] for t in tes], 'train', tr.shape[1])
