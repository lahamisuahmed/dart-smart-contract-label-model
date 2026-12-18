"""Label models that turn the votes of several analysers into a probability that a contract has a vulnerability class.

Notation, per class: V is an [n, m] array of votes (1 flagged, 0 not flagged, nan no vote). All unsupervised models use V
only; no gold label is used. Power-based voting (MultiTagging, Electronics 2024) is supervised and is fitted on gold
labels of training folds only.
"""
import itertools
import numpy as np

EPS = 1e-6


# ------------------------------------------------------------------ simple aggregation rules
def at_least(V, k):
    n_flag = np.nansum(V, 1)
    return (n_flag >= k).astype(float)


def majority(V):
    """Share of the tools that voted which flag the contract (soft majority vote)."""
    cnt = np.sum(~np.isnan(V), 1)
    return np.where(cnt > 0, np.nansum(V, 1) / np.maximum(cnt, 1), 0.0)


# ------------------------------------------------------------------ Dawid-Skene (conditionally independent tools)
def dawid_skene(V, iters=200, tol=1e-7, init=None):
    """Binary Dawid-Skene with missing votes: tool t has sensitivity a_t = P(v=1|y=1) and false-alarm rate b_t =
    P(v=1|y=0); tools are independent given y. EM from the soft majority vote."""
    obs = ~np.isnan(V); X = np.nan_to_num(V)
    q = majority(V) if init is None else init.copy()
    for _ in range(iters):
        pi = np.clip(q.mean(), 0.001, 0.999)
        a = (q[:, None] * X * obs).sum(0) + 1; a /= (q[:, None] * obs).sum(0) + 2
        b = ((1 - q)[:, None] * X * obs).sum(0) + 1; b /= ((1 - q)[:, None] * obs).sum(0) + 2
        l1 = np.log(pi) + (obs * (X * np.log(a) + (1 - X) * np.log(1 - a))).sum(1)
        l0 = np.log(1 - pi) + (obs * (X * np.log(b) + (1 - X) * np.log(1 - b))).sum(1)
        qn = 1 / (1 + np.exp(np.clip(l0 - l1, -50, 50)))
        if np.max(np.abs(qn - q)) < tol:
            q = qn; break
        q = qn
    if np.mean(a - b) < 0:                     # label switching: positives must be the class the tools flag more
        q = 1 - q
    return q


# ------------------------------------------------------------------ proposed: family-factored latent class model
def _patterns(V, members):
    """Joint 3-state pattern (0, 1, missing=2) of the tools in one family, as an integer code."""
    code = np.zeros(len(V), dtype=int)
    for j in members:
        s = np.where(np.isnan(V[:, j]), 2, V[:, j]).astype(int)
        code = code * 3 + s
    return code


def residual_dependence(V, q):
    """Correlation of the votes of each pair of tools *given* the latent label, averaged over y=1 and y=0 with the
    posterior q as weights. Tools that share detection logic err together, which shows up as residual correlation."""
    obs = ~np.isnan(V); X = np.nan_to_num(V); m = V.shape[1]
    R = np.zeros((m, m))
    for w in (q, 1 - q):
        for s, t in itertools.combinations(range(m), 2):
            ww = w * obs[:, s] * obs[:, t]
            if ww.sum() < 5:
                continue
            xs, xt = X[:, s], X[:, t]
            ms, mt = (ww * xs).sum() / ww.sum(), (ww * xt).sum() / ww.sum()
            cov = (ww * (xs - ms) * (xt - mt)).sum() / ww.sum()
            vs, vt = (ww * (xs - ms) ** 2).sum() / ww.sum(), (ww * (xt - mt) ** 2).sum() / ww.sum()
            if vs > EPS and vt > EPS:
                R[s, t] += 0.5 * cov / np.sqrt(vs * vt)
    return R + R.T


def learn_families(V, q, tau=0.2, max_size=3):
    """Greedy agglomeration of tools whose residual correlation exceeds tau (families of at most max_size tools)."""
    m = V.shape[1]; R = residual_dependence(V, q)
    fam = {j: {j} for j in range(m)}
    pairs = sorted(((R[s, t], s, t) for s, t in itertools.combinations(range(m), 2) if R[s, t] > tau), reverse=True)
    for r, s, t in pairs:
        fs, ft = fam[s], fam[t]
        if fs is ft or len(fs) + len(ft) > max_size:
            continue
        merged = fs | ft
        for j in merged:
            fam[j] = merged
    out = []
    for f in fam.values():
        if f not in out:
            out.append(f)
    return [sorted(f) for f in out], R


def family_model(V, families, extra=None, iters=300, tol=1e-7, init=None, alpha=1.0):
    """Latent class model in which families are independent given y and the tools *within* a family have an arbitrary
    joint distribution (a categorical over their joint vote patterns). Tool failures are marginalised: a pattern is
    defined over the members that ran, each observation mask has its own categorical, and a contract on which every
    member failed gets no contribution from the family. With singleton families this is exactly Dawid-Skene.
    extra: list of integer-coded sources (e.g. a binned code-view score), each its own family.
    Returns the posterior P(y=1 | votes)."""
    srcs = []                                   # (code, group of code, observed?)
    for f in families:
        k = len(f); obs = ~np.isnan(V[:, f])
        mask = (obs * (2 ** np.arange(k))).sum(1)
        code = _patterns(V, f) * (2 ** k) + mask
        srcs.append((code, 2 ** k, mask > 0))
    for e in (extra or []):
        e = np.asarray(e, int); srcs.append((e, None, np.ones(len(e), bool)))
    q = majority(V) if init is None else init.copy()
    for _ in range(iters):
        pi = np.clip(q.mean(), 0.001, 0.999)
        l1 = np.full(len(q), np.log(pi)); l0 = np.full(len(q), np.log(1 - pi))
        for code, nmask, ok in srcs:
            K = int(code.max()) + 1
            seen = np.bincount(code[ok], minlength=K) > 0
            ll = []
            for w in (q, 1 - q):
                cnt = np.bincount(code, weights=w * ok, minlength=K) + alpha * seen
                grp = np.arange(K) % nmask if nmask else np.zeros(K, int)
                tot = np.bincount(grp, weights=cnt, minlength=grp.max() + 1)
                ll.append(np.log(np.maximum(cnt, EPS) / np.maximum(tot[grp], EPS)))
            l1 += ok * ll[0][code]; l0 += ok * ll[1][code]
        qn = 1 / (1 + np.exp(np.clip(l0 - l1, -50, 50)))
        if np.max(np.abs(qn - q)) < tol:
            q = qn; break
        q = qn
    # label switching guard, as in Dawid-Skene: positives are the class the tools flag more often
    X = np.nan_to_num(V); obs = ~np.isnan(V)
    a = (q[:, None] * X * obs).sum(0) / np.maximum((q[:, None] * obs).sum(0), EPS)
    b = ((1 - q)[:, None] * X * obs).sum(0) / np.maximum(((1 - q)[:, None] * obs).sum(0), EPS)
    if np.mean(a - b) < 0:
        q = 1 - q
    return q


def dart(V, tau=0.2, max_size=3, extra=None):
    """Proposed label model: Dawid-Skene -> residual dependence -> tool families -> family-factored model."""
    q0 = dawid_skene(V)
    fams, R = learn_families(V, q0, tau, max_size)
    return family_model(V, fams, extra=extra, init=q0), fams


# ------------------------------------------------------------------ supervised baseline: power-based voting
def power_voting_fit(V, y, high_recall=0.95):
    """Roles from gold labels (training folds only): a tool with zero recall and zero precision is excluded; a voter
    with recall >= high_recall is high-performance. All high -> majority; all low -> at-least-one; mixed -> majority of
    the high OR any of the low. (The inverter role is not reproduced; see the paper.)"""
    X = np.nan_to_num(V); obs = ~np.isnan(V)
    voters, high = [], []
    for t in range(V.shape[1]):
        o = obs[:, t]
        tp = int(((X[:, t] == 1) & (y == 1) & o).sum()); fp = int(((X[:, t] == 1) & (y == 0) & o).sum())
        fn = int(((X[:, t] == 0) & (y == 1) & o).sum())
        rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
        if rec == 0 and prec == 0:
            continue
        voters.append(t); high.append(rec >= high_recall)
    return dict(voters=voters, high=high)


def power_voting_apply(V, rule):
    X = np.nan_to_num(V)
    vs, hi = np.array(rule["voters"], int), np.array(rule["high"], bool)
    if len(vs) == 0:
        return np.zeros(len(V))
    H, Lw = vs[hi], vs[~hi]
    maj = (X[:, H].sum(1) >= np.ceil(len(H) / 2)) if len(H) else np.zeros(len(V), bool)
    any_low = (X[:, Lw].sum(1) >= 1) if len(Lw) else np.zeros(len(V), bool)
    if len(Lw) == 0:
        return maj.astype(float)
    if len(H) == 0:
        return any_low.astype(float)
    return (maj | any_low).astype(float)
