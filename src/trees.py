"""CUDA tree ensembles: histogram gradient boosting (LightGBM-style) and random forest.

Both algorithms share one binned representation and one histogram split-search
kernel, so the LightGBM-versus-Random-Forest comparison cannot be explained by
differences between two libraries.  The code runs on the GPU when CUDA is
available and falls back to the CPU automatically (set FORCE_DEVICE=cpu to
force the CPU path).
"""
import os
import numpy as np
import torch

DEV = os.environ.get("FORCE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")



def _t(x, dtype=torch.float32, device=None):
    return torch.as_tensor(x, dtype=dtype, device=device or DEV)


class Binner:
    """Quantile binning fitted on training data only (all arithmetic on the GPU)."""

    def __init__(self, n_bins=64):
        self.n_bins = n_bins

    def fit(self, X):
        X = _t(X)
        n, f = X.shape
        q = torch.linspace(0, 1, self.n_bins + 1, device=DEV)[1:-1]
        Xs, _ = torch.sort(X, dim=0)
        pos = (q * (n - 1)).round().long()
        self.edges_ = Xs[pos, :].T.contiguous()      # [f, n_bins-1]
        self.n_features_ = f
        return self

    def transform(self, X):
        X = _t(X)
        out = torch.empty(X.shape, dtype=torch.int16, device=DEV)
        for j in range(X.shape[1]):
            out[:, j] = torch.bucketize(X[:, j], self.edges_[j]).to(torch.int16)
        return out


def _gather_cols(M, idx):
    """Element-wise M[i, idx[i]] for a 2-D index matrix."""
    return torch.gather(M, 1, idx.to(torch.int64))


def _tree_predict(Xb, feat, thr, leaf, depth):
    """Traverse one tree stored as per-level arrays.  Dead subtrees carry value 0."""
    n = Xb.shape[0]
    node = torch.zeros(n, dtype=torch.long, device=DEV)
    out = torch.zeros(n, dtype=torch.float32, device=DEV)
    for l in range(depth):
        f, t, v = feat[l], thr[l], leaf[l]
        if v.numel() == 0:
            continue
        fnode = f[node]
        vnode = v[node]
        out = out + vnode          # leaves carry the value, split nodes carry 0
        go_left = _gather_cols(Xb, fnode.clamp_min(0).unsqueeze(1)).squeeze(1) <= t[node]
        node = node * 2 + (~go_left).long()
    return out


def _empty_level(size=0):
    return (torch.full((size,), -1, dtype=torch.long, device=DEV),
            torch.zeros(size, dtype=torch.long, device=DEV),
            torch.zeros(size, dtype=torch.float32, device=DEV))


# --------------------------------------------------------------------------- GBDT
class TorchGBDT:
    def __init__(self, n_estimators=400, learning_rate=0.05, max_depth=6, min_child_samples=20,
                 min_child_weight=1e-3, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                 gamma=0.0, n_bins=64, task="regression", early_stopping=40, verbose=False):
        self.__dict__.update(dict(
            n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
            min_child_samples=min_child_samples, min_child_weight=min_child_weight,
            subsample=subsample, colsample_bytree=colsample_bytree, reg_lambda=reg_lambda,
            gamma=gamma, n_bins=n_bins, task=task, early_stopping=early_stopping, verbose=verbose))

    # ---------------- one tree ----------------
    def _build_tree(self, Xb, g, h, rows, feats, B, lr):
        Fs = int(feats.numel())
        n_rows = int(rows.numel())
        # column subset for this tree, gathered once (contiguous rows afterwards)
        Xt = Xb.index_select(1, feats).contiguous()
        node = torch.zeros(n_rows, dtype=torch.long, device=DEV)
        alive = torch.ones(n_rows, dtype=torch.bool, device=DEV)
        levels, imp = [], torch.zeros(Fs, dtype=torch.float64, device=DEV)
        ar = torch.arange(Fs, device=DEV)
        for l in range(self.max_depth):
            if not bool(alive.any()):
                break
            sel = torch.nonzero(alive).squeeze(1)
            r, nd = rows[sel], node[sel]
            nb = int(r.numel())
            nb_nodes = 2 ** l
            Xr = Xt.index_select(0, r).long()
            idx = (nd[:, None] * (Fs * B) + ar[None, :] * B + Xr).ravel()
            mLen = nb_nodes * Fs * B
            gw = g[r].unsqueeze(1).expand(nb, Fs).ravel()
            hw = h[r].unsqueeze(1).expand(nb, Fs).ravel()
            hg = torch.bincount(idx, weights=gw, minlength=mLen).view(nb_nodes, Fs, B)
            hh = torch.bincount(idx, weights=hw, minlength=mLen).view(nb_nodes, Fs, B)
            hc = torch.bincount(idx, minlength=mLen).view(nb_nodes, Fs, B).float()

            G = hg.cumsum(2); H = hh.cumsum(2); C = hc.cumsum(2)
            Gt, Ht, Ct = G[:, :, -1:], H[:, :, -1:], C[:, :, -1:]
            Gl, Hl, Cl = G[:, :, :-1], H[:, :, :-1], C[:, :, :-1]
            Gr, Hr, Cr = Gt - Gl, Ht - Hl, Ct - Cl
            lam = self.reg_lambda
            gain = Gl ** 2 / (Hl + lam) + Gr ** 2 / (Hr + lam) - Gt ** 2 / (Ht + lam)
            valid = ((Cl >= self.min_child_samples) & (Cr >= self.min_child_samples) &
                     (Hl >= self.min_child_weight) & (Hr >= self.min_child_weight))
            gain = torch.where(valid, gain, torch.full_like(gain, -1e18))
            best_gain, best_pos = gain.view(nb_nodes, -1).max(1)
            splittable = best_gain > self.gamma
            if l == self.max_depth - 1:          # deepest level: nodes become leaves
                splittable = torch.zeros_like(splittable)
            best_f = torch.where(splittable, best_pos // (B - 1),
                                 torch.zeros_like(best_pos))
            best_b = torch.where(splittable, best_pos % (B - 1),
                                 torch.zeros_like(best_pos))
            imp.index_add_(0, best_f[splittable], best_gain[splittable].double())

            Gtot = torch.bincount(nd, weights=g[r], minlength=nb_nodes)
            Htot = torch.bincount(nd, weights=h[r], minlength=nb_nodes)
            value = -Gtot / (Htot + lam)
            leaf_l = torch.where(splittable, torch.zeros_like(value), value * lr)
            feat_local = torch.where(splittable, best_f, torch.full_like(best_f, -1))
            # store GLOBAL feature ids so the tree can be evaluated on the full matrix
            feat_l = torch.where(splittable, feats[best_f], torch.full_like(best_f, -1))
            thr_l = best_b
            levels.append((feat_l, thr_l, leaf_l))

            f_of_row = feat_local[nd].clamp_min(0)
            x_row = Xt[r, f_of_row]
            go_left = x_row <= thr_l[nd]
            node[sel] = nd * 2 + (~go_left).long()
            alive[sel] = splittable[nd]
        while len(levels) < self.max_depth:
            levels.append(_empty_level(0))
        return levels, imp

    def _sum_trees(self, Xb, trees=None):
        trees = self.trees_ if trees is None else trees
        out = torch.zeros(Xb.shape[0], dtype=torch.float32, device=DEV)
        for tr in trees:
            out += _tree_predict(Xb, [x[0] for x in tr], [x[1] for x in tr], [x[2] for x in tr], len(tr))
        return out

    def fit(self, X, y, eval_set=None):
        self.binner_ = Binner(self.n_bins).fit(X)
        Xb = self.binner_.transform(X)
        yt = _t(y)
        n, F = X.shape
        self.trees_ = []
        if self.task == "regression":
            base = float(yt.mean()); raw = torch.full((n,), base, device=DEV)
        else:
            p = float(np.clip(yt.mean().item(), 1e-6, 1 - 1e-6))
            base = float(np.log(p / (1 - p))); raw = torch.full((n,), base, device=DEV)
        self.base_score_ = base
        imp_total = torch.zeros(F, dtype=torch.float64, device=DEV)
        Xvb = yv = None
        if eval_set is not None:
            Xv, yv = eval_set
            Xvb = self.binner_.transform(Xv)
        best, best_it, best_trees = None, -1, None
        for it in range(self.n_estimators):
            if self.task == "regression":
                g = raw - yt; h = torch.ones_like(raw)
            else:
                p = torch.sigmoid(raw); g = p - yt; h = (p * (1 - p)).clamp_min(1e-6)
            rows = torch.randperm(n, device=DEV)
            if self.subsample < 1.0:
                rows = rows[: max(2, int(self.subsample * n))]
            feats = torch.randperm(F, device=DEV)
            if self.colsample_bytree < 1.0:
                feats = feats[: max(2, int(self.colsample_bytree * F))]
            lv, imp = self._build_tree(Xb, g, h, rows, feats, self.n_bins, self.learning_rate)
            gi = torch.zeros(F, dtype=torch.float64, device=DEV); gi[feats] = imp
            imp_total += gi
            raw = raw + _tree_predict(Xb, [x[0] for x in lv], [x[1] for x in lv],
                                      [x[2] for x in lv], len(lv))
            self.trees_.append(lv)

            if Xvb is not None and ((it + 1) % 10 == 0 or it == self.n_estimators - 1):
                val = self._sum_trees(Xvb, self.trees_) + base
                if self.task == "regression":
                    sc = -float(torch.sqrt(torch.mean((val - _t(yv)) ** 2)))
                else:
                    from sklearn.metrics import roc_auc_score
                    sc = roc_auc_score(yv, torch.sigmoid(val).cpu().numpy())
                if best is None or sc > best:
                    best, best_it, best_trees = sc, it + 1, list(self.trees_)
                elif it + 1 - best_it >= self.early_stopping:
                    break
        if best_trees is not None:
            self.trees_ = best_trees
        self.best_iteration_ = len(self.trees_)
        self.feature_importance_ = imp_total.cpu().numpy()
        return self

    def decision_function(self, X):
        Xb = self.binner_.transform(X)
        return self._sum_trees(Xb).cpu().numpy() + self.base_score_

    def predict(self, X):
        r = self.decision_function(X)
        return r if self.task == "regression" else (r > 0).astype(int)

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])


# --------------------------------------------------------------------------- Random Forest
class TorchRF:
    def __init__(self, n_estimators=200, max_depth=9, min_samples_leaf=5, max_features="sqrt",
                 bootstrap=True, n_bins=32, task="regression", tree_chunk=12, seed=7):
        self.__dict__.update(dict(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            max_features=max_features, bootstrap=bootstrap, n_bins=n_bins, task=task,
            tree_chunk=tree_chunk, seed=seed))

    def _n_features(self, F):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(F)))
        if self.max_features == "log2":
            return max(1, int(np.log2(F)))
        if isinstance(self.max_features, float):
            return max(1, int(self.max_features * F))
        return int(self.max_features)

    def fit(self, X, y):
        self.binner_ = Binner(self.n_bins).fit(X)
        Xb = self.binner_.transform(X)
        yt = _t(y)
        n, F = X.shape
        B, Fs = self.n_bins, self._n_features(X.shape[1])
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        for start in range(0, self.n_estimators, self.tree_chunk):
            T = min(self.tree_chunk, self.n_estimators - start)
            if self.bootstrap:
                bidx = _t(rng.integers(0, n, size=(T, n)), torch.long)
            else:
                bidx = _t(np.tile(np.arange(n), (T, 1)), torch.long)
            rows = bidx.reshape(-1)
            tree_pos = torch.arange(T, device=DEV).repeat_interleave(n)
            node = torch.zeros(T * n, dtype=torch.long, device=DEV)
            yflat = yt[rows]
            alive = torch.ones(T * n, dtype=torch.bool, device=DEV)
            levels = [[None] * self.max_depth for _ in range(T)]
            for l in range(self.max_depth):
                if not bool(alive.any()):
                    break
                sel = torch.nonzero(alive).squeeze(1)
                r, nd = rows[sel], node[sel]
                nb_nodes = T * (2 ** l)
                gnode = tree_pos[sel] * (2 ** l) + nd
                fs = _t(rng.integers(0, F, size=(nb_nodes, Fs)), torch.long)
                frow = fs[gnode]
                xb = _gather_cols(Xb[r], frow).long()
                idx = (gnode[:, None] * (Fs * B) + torch.arange(Fs, device=DEV)[None, :] * B + xb).ravel()
                mLen = nb_nodes * Fs * B
                sy = torch.bincount(idx, weights=yflat[sel].unsqueeze(1).expand(-1, Fs).ravel(),
                                    minlength=mLen).view(nb_nodes, Fs, B)
                cn = torch.bincount(idx, minlength=mLen).view(nb_nodes, Fs, B).float()
                SY, C = sy.cumsum(2), cn.cumsum(2)
                SYt, Ct = SY[:, :, -1:], C[:, :, -1:]
                SL, CL = SY[:, :, :-1], C[:, :, :-1]
                SR, CR = SYt - SL, Ct - CL
                score = (torch.where(CL > 0, SL ** 2 / CL.clamp_min(1), torch.zeros_like(SL)) +
                         torch.where(CR > 0, SR ** 2 / CR.clamp_min(1), torch.zeros_like(SR)))
                valid = (CL >= self.min_samples_leaf) & (CR >= self.min_samples_leaf)
                score = torch.where(valid, score, torch.full_like(score, -1e18))
                best_s, best_pos = score.view(nb_nodes, -1).max(1)
                splittable = best_s > -1e17
                if l == self.max_depth - 1:
                    splittable = torch.zeros_like(splittable)
                bf = torch.where(splittable, best_pos // (B - 1), torch.zeros_like(best_pos)).unsqueeze(1)
                bb = torch.where(splittable, best_pos % (B - 1), torch.zeros_like(best_pos))
                fsel = torch.gather(fs, 1, bf).squeeze(1)
                sy_tot = torch.bincount(gnode, weights=yflat[sel], minlength=nb_nodes)
                c_tot = torch.bincount(gnode, minlength=nb_nodes).float()
                value = torch.where(c_tot > 0, sy_tot / c_tot.clamp_min(1), torch.zeros_like(sy_tot))
                leafv = torch.where(splittable, torch.zeros_like(value), value)
                for t in range(T):
                    sl = slice(t * (2 ** l), (t + 1) * (2 ** l))
                    levels[t][l] = (torch.where(splittable[sl], fsel[sl], torch.full_like(fsel[sl], -1)),
                                    bb[sl].clone(), leafv[sl].clone())
                f_of_row = fsel[gnode].clamp_min(0)
                x_row = _gather_cols(Xb[r], f_of_row.unsqueeze(1)).squeeze(1)
                node[sel] = nd * 2 + (~(x_row <= bb[gnode])).long()
                alive[sel] = splittable[gnode]
            for t in range(T):
                for l in range(self.max_depth):
                    if levels[t][l] is None:
                        levels[t][l] = _empty_level(0)
                self.trees_.append(levels[t])
        return self

    def predict(self, X):
        Xb = self.binner_.transform(X)
        out = torch.zeros(Xb.shape[0], dtype=torch.float32, device=DEV)
        for tr in self.trees_:
            out += _tree_predict(Xb, [x[0] for x in tr], [x[1] for x in tr], [x[2] for x in tr], len(tr))
        return (out / len(self.trees_)).cpu().numpy()

    def predict_proba(self, X):
        p = self.predict(X)
        return np.column_stack([1 - p, p])

# --------------------------------------------------------------------------- persistence
def export_state(model):
    """Serialise a fitted model to plain numpy (safe to pickle, reloadable on any device)."""
    return {
        "kind": type(model).__name__,
        "task": model.task,
        "n_bins": model.n_bins,
        "edges": model.binner_.edges_.cpu().numpy(),
        "base": float(getattr(model, "base_score_", 0.0)),
        "trees": [[(f.cpu().numpy(), t.cpu().numpy(), v.cpu().numpy()) for (f, t, v) in tr]
                  for tr in model.trees_],
        "params": {k: v for k, v in model.__dict__.items()
                   if isinstance(v, (int, float, str, bool)) and k not in ("base_score_",)},
    }


def load_state(state):
    kind = state["kind"]
    model = TorchGBDT() if kind == "TorchGBDT" else TorchRF()
    model.task = state["task"]
    model.n_bins = state["n_bins"]
    binner = Binner(state["n_bins"])
    binner.edges_ = _t(state["edges"])
    binner.n_features_ = state["edges"].shape[0]
    model.binner_ = binner
    model.base_score_ = state["base"]
    model.trees_ = [[(_t(f, torch.long), _t(t, torch.long), _t(v))
                     for (f, t, v) in tr] for tr in state["trees"]]
    for k, v in state.get("params", {}).items():
        setattr(model, k, v)
    return model
