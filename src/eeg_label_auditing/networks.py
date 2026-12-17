"""EEGNet-8,2 and ShallowConvNet, single and grouped, and the grouped label-run trainer used for every network refit.

* make_eegnet: EEGNet-8,2 (Lawhern et al. 2018) for C channels and T samples at 128 Hz (temporal kernel 64 = KERN in every workflow; the function's own default of 125 is kept from the original helper and is unused; F1 8,
  D 2, F2 16, dropout 0.25, max-norm 1.0 on the depthwise spatial filter and 0.25 on the classifier).
* ShallowSingle: ShallowConvNet (Schirrmeister et al. 2017) adapted to 128 Hz: temporal conv (40 filters, kernel 13,
  bias) -> spatial conv (40 x C, no bias) -> BatchNorm -> square -> average pool (1, 37) stride (1, 7) ->
  log(clamp 1e-6) -> dropout 0.5 -> dense (2 classes).
* GroupEEGNet / EEGNetG and GroupShallow: M independent networks evaluated as one block-diagonal network (grouped
  convolutions, per-model BatchNorm channels, per-model heads). The loss is the sum of per-model batch-mean
  cross-entropies and Adam is element-wise, so each model follows the trajectory of a separately trained model given
  the same initialisation, row order and dropout masks. GroupShallow applies conv_time and conv_spat as one composite
  grouped Conv1d (exactly equal to the sequential model).
* train_group_labels / run_pipeline: one model per (fold, label assignment); all models of a group share the
  initialisation (torch.manual_seed(seed) before the single-model constructor), the order of row positions
  (CPU generator seeded seed + 7919) and the dropout masks (device generator seeded seed + 104729), so two label
  assignments differ only in labels. Recipe: Adam 1e-3, batch 64, 100 epochs, final epoch, no validation set.
* run_pipeline_readouts: the same training loop with side-effect-free read-outs (per-epoch test predictions, graded
  scores at listed epochs, final-epoch predictions for every row); used for the epoch-selection routes S and S0.

Own implementation (PyTorch only).

Numerical behaviour (see numerics.py and NUMERICAL_PROFILES in the docs):
* The trainer is unchanged from the analyses. Which kernels it uses, and whether they are deterministic, is set by the
  numerical profile of the process (numerics.py): `historical` keeps the library defaults of the archived jobs (on the
  GPU: TF32 allowed in cuDNN convolutions, no deterministic algorithms); `deterministic_fp32` requests strict
  deterministic algorithms and turns TF32 off.
* Floating-point results can depend on the device, the library versions, the kernels chosen, TF32, the thread count
  and the group shape (the number of models trained as one block). On a 10-thread CPU, members of one tiny grouped
  network that differ only in labels elsewhere differed by up to 2.5e-5 (EEGNet) and 6.7e-4 (ShallowConvNet) in score
  after two epochs; with one thread the difference was 0. These are differences between members of one group, not
  between a grouped and a one-at-a-time fit.
* With the deterministic FP32 profile on one GPU, changing sibling labels or inputs at a fixed group layout changed
  no target model by a single bit on synthetic data, and groups of 55 and mixed groups of 30 gave bit-identical models
  on the tested real-data routes. Groups of 110 and single models followed slightly different numerical paths on
  synthetic data. This is evidence for the tested settings only, not a proof of invariance for every group size,
  device or library version.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

F1, D, F2, KERN, P_DROP = 8, 2, 16, 64, 0.25
K_T, N_F, POOL, STRIDE, P_SH = 13, 40, 37, 7, 0.5


def make_eegnet(C: int, T: int, kern: int = 125, F1: int = 8, D: int = 2, F2: int = 16, p: float = 0.25):
    import torch
    import torch.nn as nn

    class EEGNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.b1 = nn.Sequential(nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False), nn.BatchNorm2d(F1))
            self.dw = nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False)
            self.b2 = nn.Sequential(nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(p))
            self.b3 = nn.Sequential(nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
                                    nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
                                    nn.AvgPool2d((1, 8)), nn.Dropout(p))
            with torch.no_grad():
                n = self._feat(torch.zeros(1, 1, C, T)).shape[1]
            self.fc = nn.Linear(n, 2)

        def _feat(self, x):
            return self.b3(self.b2(self.dw(self.b1(x)))).flatten(1)

        def forward(self, x):
            return self.fc(self._feat(x))

        def max_norm(self):
            with torch.no_grad():
                self.dw.weight.data = torch.renorm(self.dw.weight.data, 2, 0, 1.0)
                self.fc.weight.data = torch.renorm(self.fc.weight.data, 2, 0, 0.25)

    return EEGNet()


class GroupEEGNet(nn.Module):
    def __init__(self, M: int, C: int, T: int, kern: int = KERN):
        super().__init__()
        self.M, self.C, self.T, self.kern = M, C, T, kern
        self.conv1 = nn.Conv2d(M, M * F1, (1, kern), padding=(0, kern // 2), groups=M, bias=False)
        self.bn1 = nn.BatchNorm2d(M * F1)
        self.dw = nn.Conv2d(M * F1, M * F1 * D, (C, 1), groups=M * F1, bias=False)
        self.bn2 = nn.BatchNorm2d(M * F1 * D)
        self.sep_dw = nn.Conv2d(M * F1 * D, M * F1 * D, (1, 16), padding=(0, 8), groups=M * F1 * D, bias=False)
        self.sep_pw = nn.Conv2d(M * F1 * D, M * F2, 1, groups=M, bias=False)
        self.bn3 = nn.BatchNorm2d(M * F2)
        with torch.no_grad():
            t1 = T + 2 * (kern // 2) - kern + 1
            t2 = t1 // 4
            t3 = t2 + 16 - 16 + 1
            self.t_final = t3 // 8
        self.n_feat = F2 * self.t_final
        self.fc_w = nn.Parameter(torch.zeros(M, 2, self.n_feat))
        self.fc_b = nn.Parameter(torch.zeros(M, 2))
        self.t_drop1, self.t_drop2 = t2, self.t_final

    # ---------------------------------------------------------------- parameter transfer (single <-> group)
    def load_single(self, m: int, single: nn.Module) -> None:
        sd = single.state_dict()
        with torch.no_grad():
            self.conv1.weight[m * F1:(m + 1) * F1] = sd["b1.0.weight"]
            for g, key in ((self.bn1, "b1.1"), (self.bn2, "b2.0"), (self.bn3, "b3.2")):
                n = sd[f"{key}.weight"].numel()
                g.weight[m * n:(m + 1) * n] = sd[f"{key}.weight"]
                g.bias[m * n:(m + 1) * n] = sd[f"{key}.bias"]
                g.running_mean[m * n:(m + 1) * n] = sd[f"{key}.running_mean"]
                g.running_var[m * n:(m + 1) * n] = sd[f"{key}.running_var"]
            self.dw.weight[m * F1 * D:(m + 1) * F1 * D] = sd["dw.weight"]
            self.sep_dw.weight[m * F1 * D:(m + 1) * F1 * D] = sd["b3.0.weight"]
            self.sep_pw.weight[m * F2:(m + 1) * F2] = sd["b3.1.weight"]
            self.fc_w[m] = sd["fc.weight"]
            self.fc_b[m] = sd["fc.bias"]

    def max_norm(self) -> None:
        with torch.no_grad():
            self.dw.weight.data = torch.renorm(self.dw.weight.data, 2, 0, 1.0)
            w = self.fc_w.data.reshape(self.M * 2, self.n_feat)
            self.fc_w.data = torch.renorm(w, 2, 0, 0.25).reshape(self.M, 2, self.n_feat)

    # ---------------------------------------------------------------- forward
    impl = "fast"  # "fast": FFT / einsum / shifted sums (same parameters); "conv": grouped nn.Conv2d (reference)

    def _front(self, x):
        """conv1 -> BN1 -> depthwise spatial conv; returns (B, M*F1*D, 1, t1)."""
        B, M = x.shape[0], self.M
        if self.impl == "conv":
            return self.dw(self.bn1(self.conv1(x)))
        k = self.kern
        xp = F.pad(x, (k // 2, k // 2))  # (B, M, C, T + k)
        n = xp.shape[-1] + k  # no circular wrap for the kept lags
        t1 = xp.shape[-1] - k + 1
        xf = torch.fft.rfft(xp, n=n)  # (B, M, C, nf)
        wf = torch.fft.rfft(self.conv1.weight.view(M, F1, k), n=n)  # (M, F1, nf)
        z = torch.fft.irfft(xf[:, :, None] * torch.conj(wf)[None, :, :, None], n=n)[..., :t1]  # (B, M, F1, C, t1)
        z = self.bn1(z.reshape(B, M * F1, self.C, t1)).view(B, M, F1, self.C, t1)
        w = self.dw.weight.view(M, F1, D, self.C)
        return torch.einsum("bmfct,mfdc->bmfdt", z, w).reshape(B, M * F1 * D, 1, t1)

    def _separable(self, h):
        """depthwise temporal (1, 16) conv, padding 8, then per-model pointwise conv; returns (B, M*F2, 1, t)."""
        if self.impl == "conv":
            return self.sep_pw(self.sep_dw(h))
        B, M = h.shape[0], self.M
        hp = F.pad(h[:, :, 0], (8, 8))  # (B, M*F1*D, t + 16)
        t3 = hp.shape[-1] - 16 + 1
        w = self.sep_dw.weight.view(M * F1 * D, 16)
        out = hp[..., 0:t3] * w[None, :, 0:1]
        for j in range(1, 16):
            out = out + hp[..., j:j + t3] * w[None, :, j:j + 1]
        pw = self.sep_pw.weight.view(M, F2, F1 * D)
        return torch.einsum("bmit,moi->bmot", out.view(B, M, F1 * D, t3), pw).reshape(B, M * F2, 1, t3)

    def forward(self, x: torch.Tensor, masks=None, pair_of=None) -> torch.Tensor:
        """x: (B, M, C, T). masks: None (eval / no dropout) or (m1, m2) with shapes (B, P, F1*D, 1, t_drop1) and
        (B, P, F2, 1, t_drop2), already scaled by 1/(1-p); pair_of: (M,) long, the pair of each model."""
        B, M = x.shape[0], self.M
        h = self._front(x)
        h = F.avg_pool2d(F.elu(self.bn2(h)), (1, 4))
        if masks is not None:
            h = (h.view(B, M, F1 * D, 1, -1) * masks[0][:, pair_of]).view(B, M * F1 * D, 1, -1)
        h = self._separable(h)
        h = F.avg_pool2d(F.elu(self.bn3(h)), (1, 8))
        if masks is not None:
            h = (h.view(B, M, F2, 1, -1) * masks[1][:, pair_of]).view(B, M * F2, 1, -1)
        f = h.reshape(B, M, self.n_feat)
        return torch.einsum("bmf,mkf->bmk", f, self.fc_w) + self.fc_b[None]


class EEGNetG(GroupEEGNet):
    p_drop = 0.25

    def mask_shapes(self):
        return [(F1 * D, self.t_drop1), (F2, self.t_drop2)]

    @staticmethod
    def make_single(C, T):
        return make_eegnet(C, T, kern=KERN)


class ShallowSingle(nn.Module):
    def __init__(self, C: int, T: int):
        super().__init__()
        self.conv_time = nn.Conv2d(1, N_F, (1, K_T))
        self.conv_spat = nn.Conv2d(N_F, N_F, (C, 1), bias=False)
        self.bn = nn.BatchNorm2d(N_F)
        self.drop = nn.Dropout(P_SH)
        self.t_out = (T - K_T + 1 - POOL) // STRIDE + 1
        self.fc = nn.Linear(N_F * self.t_out, 2)

    def forward(self, x):  # x: (B, 1, C, T)
        h = self.bn(self.conv_spat(self.conv_time(x)))
        h = F.avg_pool2d(h * h, (1, POOL), (1, STRIDE))
        h = self.drop(torch.log(torch.clamp(h, min=1e-6)))
        return self.fc(h.flatten(1))


class GroupShallow(nn.Module):
    p_drop = P_SH

    def __init__(self, M: int, C: int, T: int):
        super().__init__()
        self.M, self.C, self.T = M, C, T
        self.w_time = nn.Parameter(torch.zeros(M, N_F, K_T))
        self.b_time = nn.Parameter(torch.zeros(M, N_F))
        self.w_spat = nn.Parameter(torch.zeros(M, N_F, N_F, C))  # [k, f, c]
        self.bn = nn.BatchNorm2d(M * N_F)
        self.t_out = (T - K_T + 1 - POOL) // STRIDE + 1
        self.fc_w = nn.Parameter(torch.zeros(M, 2, N_F * self.t_out))
        self.fc_b = nn.Parameter(torch.zeros(M, 2))

    @staticmethod
    def make_single(C, T):
        return ShallowSingle(C, T)

    def mask_shapes(self):
        return [(N_F, self.t_out)]

    def load_single(self, m: int, s: ShallowSingle) -> None:
        with torch.no_grad():
            self.w_time[m] = s.conv_time.weight[:, 0, 0, :]
            self.b_time[m] = s.conv_time.bias
            self.w_spat[m] = s.conv_spat.weight[:, :, :, 0]
            sl = slice(m * N_F, (m + 1) * N_F)
            self.bn.weight[sl] = s.bn.weight
            self.bn.bias[sl] = s.bn.bias
            self.bn.running_mean[sl] = s.bn.running_mean
            self.bn.running_var[sl] = s.bn.running_var
            self.fc_w[m] = s.fc.weight
            self.fc_b[m] = s.fc.bias

    def max_norm(self) -> None:  # ShallowConvNet has no max-norm constraint
        return None

    def forward(self, x, masks=None, pair_of=None):  # x: (B, M, C, T)
        B, M = x.shape[0], self.M
        V = torch.einsum("mkfc,mft->mkct", self.w_spat, self.w_time).reshape(M * N_F, self.C, K_T)
        b = torch.einsum("mkfc,mf->mk", self.w_spat, self.b_time).reshape(M * N_F)
        h = F.conv1d(x.reshape(B, M * self.C, self.T), V, b, groups=M)  # (B, M*N_F, T-K_T+1)
        h = self.bn(h[:, :, None, :])
        h = F.avg_pool2d(h * h, (1, POOL), (1, STRIDE))
        h = torch.log(torch.clamp(h, min=1e-6))
        if masks is not None:
            h = (h.view(B, M, N_F, 1, -1) * masks[0][:, pair_of]).view(B, M * N_F, 1, -1)
        f = h.reshape(B, M, N_F * self.t_out)
        return torch.einsum("bmf,mkf->bmk", f, self.fc_w) + self.fc_b[None]


def draw_masks(model, B, P, gen, device):
    keep = 1.0 - model.p_drop
    return tuple((torch.rand((B, P, ch, 1, t), generator=gen, device=device) < keep).float() / keep
                 for ch, t in model.mask_shapes())


def train_group_labels(cls, X: torch.Tensor, Y: torch.Tensor, rows: np.ndarray, seed: int, device,
                       epochs: int = 100, bs: int = 64, lr: float = 1e-3):
    """X (n, C, T); Y (M, n) long labels per model; rows (M, n_rows) training rows per model (equal n_rows)."""
    M, n_rows = rows.shape
    C, T = X.shape[1], X.shape[2]
    model = cls(M, C, T).to(device)
    torch.manual_seed(int(seed))
    single = cls.make_single(C, T)
    for m in range(M):
        model.load_single(m, single)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rows_t = torch.as_tensor(rows, device=device, dtype=torch.long)
    pair_t = torch.zeros(M, dtype=torch.long, device=device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7_919)
    mgen = torch.Generator(device=device).manual_seed(int(seed) + 104_729)
    model.train()
    for _ in range(epochs):
        order = rows_t[:, torch.randperm(n_rows, generator=gen).to(device)]
        for i in range(0, n_rows, bs):
            idx = order[:, i:i + bs]
            B = idx.shape[1]
            if B < 2:
                continue
            logits = model(X[idx].permute(1, 0, 2, 3), draw_masks(model, B, 1, mgen, device), pair_t)
            loss = F.cross_entropy(logits.permute(1, 2, 0), torch.gather(Y, 1, idx), reduction="none").mean(dim=1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.max_norm()
    return model


@torch.no_grad()
def predict_rows(model, X: torch.Tensor, rows: np.ndarray, chunk: int = 64) -> torch.Tensor:
    """Each model on its own test rows: rows (M, n) -> logit(class 1) - logit(class 0), shape (M, n)."""
    model.eval()
    r = torch.as_tensor(rows, device=X.device, dtype=torch.long)
    out = []
    for i in range(0, r.shape[1], chunk):
        lg = model(X[r[:, i:i + chunk]].permute(1, 0, 2, 3))          # (B, M, 2)
        out.append((lg[..., 1] - lg[..., 0]).permute(1, 0))
    return torch.cat(out, dim=1)


def run_pipeline(name: str, X: torch.Tensor, fold: np.ndarray, labels_w: np.ndarray, seed: int, device,
                 epochs: int = 100, max_group: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Cross-validated predictions for every label run: (pred (n_runs, n_w) int8, score (n_runs, n_w) float32).

    One model per (fold, label run); models are trained in groups of at most max_group. Every fold must have the
    same number of training rows."""
    cls = MODELS[name]
    n_runs, n_w = labels_w.shape
    folds = np.unique(fold)
    tr = {int(k): np.flatnonzero(fold != k) for k in folds}
    te = {int(k): np.flatnonzero(fold == k) for k in folds}
    if len({v.size for v in tr.values()}) != 1 or len({v.size for v in te.values()}) != 1:
        raise ValueError("folds must be of equal size")
    Y = torch.as_tensor(labels_w.astype(np.int64), device=device)
    jobs = [(int(k), r) for k in folds for r in range(n_runs)]
    pred = np.full((n_runs, n_w), -1, dtype=np.int8)
    score = np.zeros((n_runs, n_w), dtype=np.float32)
    for i in range(0, len(jobs), max_group):
        grp = jobs[i:i + max_group]
        rows = np.stack([tr[k] for k, _ in grp])
        model = train_group_labels(cls, X, Y[[r for _, r in grp]], rows, seed, device, epochs=epochs)
        s = predict_rows(model, X, np.stack([te[k] for k, _ in grp])).float().cpu().numpy()
        for j, (k, r) in enumerate(grp):
            score[r, te[k]] = s[j]
            pred[r, te[k]] = (s[j] > 0).astype(np.int8)
        del model
    if (pred < 0).any() or not np.isfinite(score).all():
        raise FloatingPointError("unscored or non-finite deep output")
    return pred, score


@torch.no_grad()
def _scores(model, X: torch.Tensor, rows_t: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Each model on its own rows: rows_t (M, n) -> logit(class 1) - logit(class 0), shape (M, n). Evaluation mode."""
    model.eval()
    out = []
    for i in range(0, rows_t.shape[1], chunk):
        lg = model(X[rows_t[:, i:i + chunk]].permute(1, 0, 2, 3))          # (B, M, 2)
        out.append((lg[..., 1] - lg[..., 0]).permute(1, 0))
    model.train()
    return torch.cat(out, dim=1)


def train_group_readouts(cls, X: torch.Tensor, Y: torch.Tensor, rows: np.ndarray, test_rows: np.ndarray, seed: int,
                         device, epochs: int, score_epochs: tuple, bs: int = 64, lr: float = 1e-3) -> dict:
    """X (n, C, T); Y (M, n) labels per model; rows (M, n_rows) training rows; test_rows (M, n_test).

    Returns pred_ep (epochs, M, n_test) bool, score (len(score_epochs), M, n_test) float32 and
    fit_final (M, n) bool (final-epoch prediction of each model for every row)."""
    M, n_rows = rows.shape
    C, T = X.shape[1], X.shape[2]
    model = cls(M, C, T).to(device)
    torch.manual_seed(int(seed))
    single = cls.make_single(C, T)
    for m in range(M):
        model.load_single(m, single)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rows_t = torch.as_tensor(rows, device=device, dtype=torch.long)
    test_t = torch.as_tensor(test_rows, device=device, dtype=torch.long)
    pair_t = torch.zeros(M, dtype=torch.long, device=device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7_919)
    mgen = torch.Generator(device=device).manual_seed(int(seed) + 104_729)
    pred_ep = torch.zeros((epochs, M, test_rows.shape[1]), dtype=torch.bool, device=device)
    score = {}
    model.train()
    for ep in range(1, epochs + 1):
        order = rows_t[:, torch.randperm(n_rows, generator=gen).to(device)]
        for i in range(0, n_rows, bs):
            idx = order[:, i:i + bs]
            B = idx.shape[1]
            if B < 2:
                continue
            logits = model(X[idx].permute(1, 0, 2, 3), draw_masks(model, B, 1, mgen, device), pair_t)
            loss = F.cross_entropy(logits.permute(1, 2, 0), torch.gather(Y, 1, idx), reduction="none").mean(dim=1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.max_norm()
        s = _scores(model, X, test_t)
        pred_ep[ep - 1] = s > 0
        if ep in score_epochs:
            score[ep] = s.float().cpu().numpy()
    all_t = torch.arange(X.shape[0], device=device)[None, :].expand(M, -1)
    fit_final = (_scores(model, X, all_t) > 0).cpu().numpy()
    del model, opt
    return {"pred_ep": pred_ep.cpu().numpy(), "score": np.stack([score[e] for e in score_epochs]), "fit_final": fit_final}


def run_pipeline_readouts(name: str, X: torch.Tensor, fold: np.ndarray, labels_w: np.ndarray, seed: int, device,
                 epochs: int = 100, score_epochs: tuple = (25, 50, 100), max_group: int = 80) -> dict:
    """Cross-validated read-outs for every label run.

    Returns pred_ep (epochs, n_runs, n_w) bool; score (len(score_epochs), n_runs, n_w) float32;
    fit_final (n_runs, n_folds, n_w) bool, the final-epoch prediction of the (fold, run) model for every row.
    One model per (fold, label run); every fold must have the same number of training rows."""
    cls = MODELS[name]
    n_runs, n_w = labels_w.shape
    folds = [int(k) for k in np.unique(fold)]
    tr = {k: np.flatnonzero(fold != k) for k in folds}
    te = {k: np.flatnonzero(fold == k) for k in folds}
    if len({v.size for v in tr.values()}) != 1 or len({v.size for v in te.values()}) != 1:
        raise ValueError("folds must be of equal size")
    Y = torch.as_tensor(labels_w.astype(np.int64), device=device)
    jobs = [(k, r) for k in folds for r in range(n_runs)]
    pred_ep = np.zeros((epochs, n_runs, n_w), dtype=bool)
    score = np.zeros((len(score_epochs), n_runs, n_w), dtype=np.float32)
    fit_final = np.zeros((n_runs, len(folds), n_w), dtype=bool)
    seen = np.zeros((n_runs, n_w), dtype=bool)
    for i in range(0, len(jobs), max_group):
        grp = jobs[i:i + max_group]
        out = train_group_readouts(cls, X, Y[[r for _, r in grp]], np.stack([tr[k] for k, _ in grp]),
                                   np.stack([te[k] for k, _ in grp]), seed, device, epochs, tuple(score_epochs))
        for j, (k, r) in enumerate(grp):
            pred_ep[:, r, te[k]] = out["pred_ep"][:, j]
            score[:, r, te[k]] = out["score"][:, j]
            fit_final[r, folds.index(k)] = out["fit_final"][j]
            seen[r, te[k]] = True
    if not seen.all() or not np.isfinite(score).all():
        raise FloatingPointError("unscored or non-finite deep output")
    return {"pred_ep": pred_ep, "score": score, "fit_final": fit_final}


MODELS = {"EEGNet": EEGNetG, "Shallow": GroupShallow}
