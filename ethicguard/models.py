"""Stage 3 detectors and the baselines. Every detector returns scores on all rows; the
threshold tau is always chosen on validation benign scores (target FPR, as in v4)."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from . import config as C


def _torch():
    import torch
    return torch, ("cuda" if torch.cuda.is_available() else "cpu")


def smote(X, y, seed):
    """SMOTE on TRAINING rows only (called after the chronological split)."""
    from imblearn.over_sampling import SMOTE
    npos = int(y.sum())
    if npos < 2:
        return X, y, {"applied": False, "reason": f"{npos} positive training rows"}
    k = min(5, npos - 1)
    target = max(npos, int(0.1 * (len(y) - npos)))   # minority raised to 10% of majority
    Xs, ys = SMOTE(sampling_strategy={1: target}, k_neighbors=k, random_state=seed).fit_resample(X, y)
    return Xs, ys, {"applied": True, "k_neighbors": k, "positives_before": npos, "positives_after": int(ys.sum())}


def iforest(Xtr, Xall, seed):
    m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xtr)
    tr = np.sort(-m.score_samples(Xtr))

    def score(A):  # ECDF against training anomaly scores, in [0, 1]
        return np.searchsorted(tr, -m.score_samples(A), side="right") / len(tr)
    return score(Xall), score


def mlp(Xtr, ytr, Xall, seed, epochs=8, hidden=(64, 32)):
    torch, dev = _torch()
    torch.manual_seed(seed)
    layers, d = [], Xtr.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU()]
        d = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(d, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    X = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    y = torch.tensor(ytr, dtype=torch.float32, device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g).to(dev)
        for i in range(0, len(X), 4096):
            b = perm[i:i + 4096]
            opt.zero_grad()
            loss_fn(net(X[b]).squeeze(1), y[b]).backward()
            opt.step()
    net.eval()

    def predict(A):
        with torch.no_grad():
            out = []
            for i in range(0, len(A), 65536):
                out.append(torch.sigmoid(net(torch.tensor(A[i:i + 65536], dtype=torch.float32,
                                                          device=dev)).squeeze(1)).cpu().numpy())
            return np.concatenate(out) if out else np.zeros(0)
    return predict(Xall), predict


def xgb(Xtr, ytr, Xall, seed):
    from xgboost import XGBClassifier
    _, dev = _torch()
    m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                      colsample_bytree=0.8, tree_method="hist", device=dev, random_state=seed,
                      eval_metric="logloss")
    m.fit(Xtr, ytr)
    return m.predict_proba(Xall)[:, 1]


def sequences(S, users, length=7):
    """For each row, the user's previous length-1 records plus the current one (zero-padded)."""
    n, d = S.shape
    out = np.zeros((n, length, d), np.float32)
    start = 0
    for i in range(1, n + 1):
        if i == n or users[i] != users[start]:
            for j in range(start, i):
                lo = max(start, j - length + 1)
                out[j, length - (j - lo + 1):] = S[lo:j + 1]
            start = i
    return out


def lstm(S, users, train_mask, y, seed, epochs=3, hidden=64):
    torch, dev = _torch()
    torch.manual_seed(seed)
    Q = sequences(S, users)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l = torch.nn.LSTM(Q.shape[2], hidden, batch_first=True)
            self.o = torch.nn.Linear(hidden, 1)

        def forward(self, x):
            return self.o(self.l(x)[0][:, -1]).squeeze(1)
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    tr = np.where(train_mask)[0]
    npos = max(int(y[tr].sum()), 1)
    pw = torch.tensor(min((len(tr) - npos) / npos, 1000.0), device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), 2048):
            b = perm[i:i + 2048]
            opt.zero_grad()
            loss_fn(net(torch.tensor(Q[b], device=dev)), torch.tensor(y[b], dtype=torch.float32, device=dev)).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(net(torch.tensor(Q[i:i + 32768], device=dev))).cpu().numpy()
                               for i in range(0, len(Q), 32768)])


def choose_weight(s_if, p_clf, y_val):
    """Ensemble weight w (score = w*IF + (1-w)*clf) maximising validation average precision."""
    if y_val.sum() < 3:
        return 0.5, {"fallback": True, "reason": f"{int(y_val.sum())} positive validation rows"}
    best = max(C.WEIGHT_GRID, key=lambda w: average_precision_score(y_val, w * s_if + (1 - w) * p_clf))
    return best, {"fallback": False}


def threshold(scores_val, y_val):
    benign = scores_val[y_val == 0]
    return float(np.quantile(benign, 1 - C.TARGET_FPR))
