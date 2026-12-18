"""CPU detector trained on soft labels, cross-fitted over duplicate-aware folds."""
import re
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from .features import CodeView, strip_comments, abstract_tokens


# ------------------------------------------------------------------ duplicate-aware groups
def groups(codes, jaccard=0.8, min_tokens=20):
    """Contracts that are identical after normalisation, or whose identifier sets overlap by Jaccard >= 0.8, share a
    group, so that no near-copy of a test contract is in its training folds."""
    norm = [re.sub(r"\s+", " ", strip_comments(c).lower()).strip() for c in codes]
    toks = [set(re.findall(r"[A-Za-z_]\w*", n)) for n in norm]
    vocab = {}
    rows, cols = [], []
    for i, t in enumerate(toks):
        for w in t:
            rows.append(i); cols.append(vocab.setdefault(w, len(vocab)))
    M = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(codes), len(vocab)))
    inter = (M @ M.T).tocoo(); size = np.asarray(M.sum(1)).ravel()
    parent = list(range(len(codes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j, v in zip(inter.row, inter.col, inter.data):
        if i < j and size[i] >= min_tokens and size[j] >= min_tokens and v / (size[i] + size[j] - v) >= jaccard:
            parent[find(i)] = find(j)
    first = {}
    for i, n in enumerate(norm):
        if n in first:
            parent[find(i)] = find(first[n])
        else:
            first[n] = i
    return np.array([find(i) for i in range(len(codes))])


def folds(g, k=5, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(g); rng.shuffle(ug)
    fold_of = {x: i % k for i, x in enumerate(ug)}
    return np.array([fold_of[x] for x in g])


# ------------------------------------------------------------------ soft-label classifier
def _soft(X, q):
    """Duplicate every row as a positive with weight q and a negative with weight 1-q."""
    Xd = sparse.vstack([X, X]) if sparse.issparse(X) else np.vstack([X, X])
    y = np.r_[np.ones(len(q)), np.zeros(len(q))]; w = np.r_[q, 1 - q]
    keep = w > 1e-4
    return Xd[keep], y[keep], w[keep]


class SoftDetector:
    """Logistic regression on TF-IDF + scaled pattern features, blended with gradient boosting on the pattern
    features. Trained with probabilistic labels; class imbalance is left as it is so that outputs stay calibrated to
    the label posterior."""

    def __init__(self, C=4.0, seed=0):
        self.C, self.seed = C, seed

    def fit(self, Xs, Xd, q):
        self.sc = StandardScaler().fit(Xd)
        Xl = sparse.hstack([Xs, sparse.csr_matrix(self.sc.transform(Xd))]).tocsr()
        X1, y1, w1 = _soft(Xl, q)
        self.lr = LogisticRegression(C=self.C, max_iter=3000, solver="liblinear").fit(X1, y1, sample_weight=w1)
        X2, y2, w2 = _soft(Xd, q)
        self.gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                 l2_regularization=1.0, random_state=self.seed).fit(X2, y2, sample_weight=w2)
        return self

    def predict(self, Xs, Xd):
        Xl = sparse.hstack([Xs, sparse.csr_matrix(self.sc.transform(Xd))]).tocsr()
        return 0.5 * self.lr.predict_proba(Xl)[:, 1] + 0.5 * self.gb.predict_proba(Xd)[:, 1]


_DENSE, _ABS = {}, {}


def dense_cache(codes):
    key = id(codes)
    if key not in _DENSE:
        _DENSE[key] = CodeView().dense(codes)
    return _DENSE[key]


def abstract_cache(codes, idx):
    key = id(codes)
    if key not in _ABS:
        _ABS[key] = [abstract_tokens(c) for c in codes]
    return [_ABS[key][i] for i in idx]


def cross_fit(codes, Q, fold, seed=0):
    """Q: [n, C] soft labels. Returns out-of-fold probabilities [n, C]; the code view is refitted inside each fold."""
    n, C = Q.shape; P = np.zeros((n, C))
    Xd_all = dense_cache(codes)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        cv = CodeView(); cv.vec.fit(abstract_cache(codes, np.where(tr)[0]))
        Xs_tr = cv.vec.transform(abstract_cache(codes, np.where(tr)[0])); Xd_tr = Xd_all[tr]
        Xs_te = cv.vec.transform(abstract_cache(codes, np.where(te)[0])); Xd_te = Xd_all[te]
        for c in range(C):
            q = Q[tr, c]
            if q.max() - q.min() < 1e-6:
                P[te, c] = q.mean(); continue
            P[te, c] = SoftDetector(seed=seed).fit(Xs_tr, Xd_tr, q).predict(Xs_te, Xd_te)
    return P
