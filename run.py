"""Full experiment. Data are streamed into memory (dart.data); only results are written (results/)."""
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score, average_precision_score
from dart import data, labelmodels as lm, detector as dt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]; K = 5; ROUNDS = 2; BINS = 5; B = 2000
t0 = time.time()
D = data.load(); Y = D["Y"]; V = D["V"]; tools = np.array(D["tools"]); codes = list(D["meta"].code)
C = data.CLASSES; n = len(Y); Yv = Y.values
print(f"loaded {n} contracts, {len(tools)} tools in {time.time()-t0:.0f}s"); sys.stdout.flush()
g = dt.groups(codes); print("duplicate-aware groups:", len(np.unique(g)))


def class_votes(k):
    Vc = V[:, :, k]; keep = ~np.all(np.isnan(Vc), 0)
    return Vc[:, keep], tools[keep]


def f1(y, p, t=0.5):
    pr = p >= t; tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = (~pr & (y == 1)).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def bins(s):
    r = pd.Series(s).rank(pct=True).values
    return np.minimum((r * BINS).astype(int), BINS - 1)


# ------------------------------------------------------------------ 1. label models (no gold)
LM = {m: np.zeros((n, len(C))) for m in ["AtLeastOne", "AtLeastTwo", "Majority", "DawidSkene", "DART-tools"]}
FAM = {}
for k, c in enumerate(C):
    Vc, tn = class_votes(k)
    LM["AtLeastOne"][:, k] = lm.at_least(Vc, 1); LM["AtLeastTwo"][:, k] = lm.at_least(Vc, 2)
    LM["Majority"][:, k] = (lm.majority(Vc) >= 0.5).astype(float)
    LM["DawidSkene"][:, k] = lm.dawid_skene(Vc)
    q, fams = lm.dart(Vc); LM["DART-tools"][:, k] = q
    FAM[c] = [list(tn[f]) for f in fams if len(f) > 1]

# ------------------------------------------------------------------ 2. power-based voting (supervised, cross-fitted on gold)
LM["PowerVoting (gold-fitted)"] = np.zeros((n, len(C)))
fold0 = dt.folds(g, K, 0)
for k, c in enumerate(C):
    Vc, _ = class_votes(k)
    for f in range(K):
        tr, te = fold0 != f, fold0 == f
        rule = lm.power_voting_fit(Vc[tr], Yv[tr, k])
        LM["PowerVoting (gold-fitted)"][te, k] = lm.power_voting_apply(Vc[te], rule)
print(f"label models done {time.time()-t0:.0f}s"); sys.stdout.flush()

# ------------------------------------------------------------------ 3. two-view DART: tools + CPU code view, co-trained
TWO, DET = {}, {}
CK = os.path.join(OUT, "checkpoint_seed{}.npz")
for s in SEEDS:
    if os.path.exists(CK.format(s)):                      # resume: training of this seed already finished
        z = np.load(CK.format(s), allow_pickle=True)
        TWO[s] = z["two"]
        for nm in ["AtLeastTwo", "Majority", "DawidSkene", "DART"]:
            DET[(s, f"CodeDetector<-{nm}")] = z[nm]
        print(f"seed {s} loaded from checkpoint"); continue
    fold = dt.folds(g, K, s)
    Q = LM["DawidSkene"].copy()
    for r in range(ROUNDS):
        P = dt.cross_fit(codes, Q, fold, seed=s)
        Qn = np.zeros_like(Q)
        for k, c in enumerate(C):
            Vc, _ = class_votes(k)
            q0 = lm.dawid_skene(Vc)
            fams, _ = lm.learn_families(Vc, q0)
            Qn[:, k] = lm.family_model(Vc, fams, extra=[bins(P[:, k])], init=Q[:, k])
        Q = Qn
        print(f"seed {s} round {r}: done {time.time()-t0:.0f}s"); sys.stdout.flush()
    TWO[s] = Q
    # detectors from source code only, trained (cross-fitted) on each label source; gold never used
    for name in ["AtLeastTwo", "Majority", "DawidSkene"]:
        DET[(s, f"CodeDetector<-{name}")] = dt.cross_fit(codes, LM[name], fold, seed=s)
    DET[(s, "CodeDetector<-DART")] = dt.cross_fit(codes, Q, fold, seed=s)
    np.savez(CK.format(s), two=Q, **{nm: DET[(s, f"CodeDetector<-{nm}")] for nm in ["AtLeastTwo", "Majority", "DawidSkene", "DART"]})
    print(f"seed {s} detectors done {time.time()-t0:.0f}s"); sys.stdout.flush()
LM["DART (tools+code)"] = np.mean([TWO[s] for s in SEEDS], 0)


# ------------------------------------------------------------------ 4. evaluation against human labels
def scores(P, idx=None, binary=False):
    idx = np.arange(n) if idx is None else idx
    out = {}
    for k, c in enumerate(C):
        y, p = Yv[idx, k], P[idx, k]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        out[c] = dict(f1=f1(y, p), auroc=np.nan if binary else roc_auc_score(y, p),
                      auprc=np.nan if binary else average_precision_score(y, p), pos=int(y.sum()))
    return out


def macro(sc, key):
    return float(np.nanmean([v[key] for v in sc.values()]))


def fast_auc(y, p):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def paired_boot(Pa, Pb, key, idx=None, seed=0):
    idx = np.arange(n) if idx is None else idx
    rng = np.random.default_rng(seed); d = []
    for _ in range(B):
        i = rng.choice(idx, len(idx))
        va, vb = [], []
        for k in range(len(C)):
            y = Yv[i, k]
            if y.sum() == 0 or y.sum() == len(y):
                continue
            if key == "f1":
                va.append(f1(y, Pa[i, k])); vb.append(f1(y, Pb[i, k]))
            else:
                va.append(fast_auc(y, Pa[i, k])); vb.append(fast_auc(y, Pb[i, k]))
        d.append(np.mean(va) - np.mean(vb))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


rows, per_class = [], []
binary = {"AtLeastOne", "AtLeastTwo", "Majority", "PowerVoting (gold-fitted)"}
for name, P in LM.items():
    sc = scores(P, binary=name in binary)
    rows.append(dict(track="label model", method=name, macro_f1=macro(sc, "f1"), macro_auroc=macro(sc, "auroc"),
                     macro_auprc=macro(sc, "auprc")))
    per_class += [dict(track="label model", method=name, cls=c, **v) for c, v in sc.items()]
for j, t in enumerate(tools):                         # each analyser on its own (classes it can report)
    P = np.nan_to_num(V[:, j, :]); sc = scores(P, binary=True)
    covered = [c for c in C if D["cover"].loc[t, c]]
    rows.append(dict(track="single analyser", method=t, macro_f1=float(np.mean([sc[c]["f1"] for c in covered if c in sc])),
                     macro_auroc=np.nan, macro_auprc=np.nan, classes=len(covered)))
names = sorted({k[1] for k in DET})
for name in names:
    P = np.mean([DET[(s, name)] for s in SEEDS], 0); sc = scores(P)
    rows.append(dict(track="code-only detector", method=name, macro_f1=macro(sc, "f1"), macro_auroc=macro(sc, "auroc"),
                     macro_auprc=macro(sc, "auprc"),
                     f1_by_seed=[macro(scores(DET[(s, name)]), "f1") for s in SEEDS],
                     auroc_by_seed=[macro(scores(DET[(s, name)]), "auroc") for s in SEEDS]))
    per_class += [dict(track="code-only detector", method=name, cls=c, **v) for c, v in sc.items()]

# GPT-4o (Salzano et al.) on the contracts it was run on, beside every method on the same contracts
gi = np.array([Y.index.get_loc(k) for k in D["gpt"].index])
Pg = np.zeros((n, len(C))); Pg[gi] = D["gpt"].values
sub = []
for name, P in [("GPT-4o (Salzano et al.)", Pg)] + list(LM.items()) + \
        [(nm, np.mean([DET[(s, nm)] for s in SEEDS], 0)) for nm in names]:
    sc = scores(P, gi, binary=name in binary or name.startswith("GPT"))
    sub.append(dict(method=name, contracts=len(gi), macro_f1=macro(sc, "f1"), macro_auroc=macro(sc, "auroc")))

# paired tests against the strongest unsupervised baseline (Dawid-Skene) and the gold-fitted power voting
tests = []
for a, b, key in [("DART (tools+code)", "DawidSkene", "auroc"), ("DART (tools+code)", "DawidSkene", "f1"),
                  ("DART (tools+code)", "PowerVoting (gold-fitted)", "f1"), ("DART-tools", "DawidSkene", "auroc")]:
    lo, hi = paired_boot(LM[a], LM[b], key)
    tests.append(dict(a=a, b=b, metric=f"macro {key}", ci_lo=lo, ci_hi=hi, established=bool(lo > 0 or hi < 0)))
Pd = np.mean([DET[(s, "CodeDetector<-DART")] for s in SEEDS], 0)
for base in ["CodeDetector<-AtLeastTwo", "CodeDetector<-DawidSkene", "CodeDetector<-Majority"]:
    Pb = np.mean([DET[(s, base)] for s in SEEDS], 0)
    for key in ("auroc", "f1"):
        lo, hi = paired_boot(Pd, Pb, key)
        tests.append(dict(a="CodeDetector<-DART", b=base, metric=f"macro {key}", ci_lo=lo, ci_hi=hi,
                          established=bool(lo > 0 or hi < 0)))

R = pd.DataFrame(rows); PC = pd.DataFrame(per_class); S = pd.DataFrame(sub); T = pd.DataFrame(tests)
R.to_csv(f"{OUT}/summary.csv", index=False); PC.to_csv(f"{OUT}/per_class.csv", index=False)
S.to_csv(f"{OUT}/gpt_subset.csv", index=False); T.to_csv(f"{OUT}/paired_tests.csv", index=False)
json.dump(dict(contracts=n, groups=int(len(np.unique(g))), gold_positives=Y.sum().to_dict(), families=FAM,
               coverage=D["cover"].sum().to_dict(), seconds=time.time() - t0, seeds=SEEDS, folds=K, rounds=ROUNDS),
          open(f"{OUT}/run_info.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(R.drop(columns=[c for c in R.columns if c.endswith("by_seed")]).round(3).to_string())
print(S.round(3).to_string()); print(T.round(3).to_string())
print("families:", FAM); print(f"total {time.time()-t0:.0f}s")
