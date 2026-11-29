"""Ensembles of probabilistic dynamics models (MLP and GRU), sharing normalization, calibration, and elites.

Each member maps (s, a) [or history (s_{<=t}, a_{<=t})] -> Gaussian over (delta_last_frame, r), plus
logits for cost and termination. Members see bootstrap resamples of the real replay buffer, so
their disagreement on the predicted next-state mean estimates epistemic uncertainty:

    u(s, a) = mean_j  Var_i[ mu_i(s, a)_j ]      (j over normalized predicted state dims, i over members)

When `frame_stack > 1` (`obs_dim > raw_obs_dim`), only the newest frame's delta is predicted; older
stacked frames are shifted deterministically on rollout steps. Cost logits trained with `pos_weight`
are prior-corrected by subtracting `log(pos_weight)` before `sigmoid` so `cost_p >= 0.5` remains
calibrated. Per-member holdout validation MSE selects the top `elite_k` members for rollout sampling.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EnsembleLinear(nn.Module):

    def __init__(self, n_members, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_members, d_in, d_out))
        self.bias = nn.Parameter(torch.zeros(n_members, 1, d_out))
        bound = 1.0 / np.sqrt(d_in)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x):  # x: [E, N, d_in]
        return torch.baddbmm(self.bias, x, self.weight)


class _BaseEnsemble(nn.Module):
    """Shared input/output normalization, calibrated heads, elite tracking, and rollout decoding."""

    def __init__(self, obs_dim, act_dim, n_members=7, elite_k=5, raw_obs_dim=None, rew_weight=2.0):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_members = n_members
        self.elite_k = min(elite_k, n_members)
        self.pred_dim = raw_obs_dim or obs_dim
        self.rew_weight = rew_weight
        self.n_gauss = self.pred_dim + 1  # delta_last_frame, r

        self.max_logvar = nn.Parameter(torch.full((1, 1, self.n_gauss), 0.5))
        self.min_logvar = nn.Parameter(torch.full((1, 1, self.n_gauss), -10.0))
        self.register_buffer("in_mu", torch.zeros(obs_dim + act_dim))
        self.register_buffer("in_std", torch.ones(obs_dim + act_dim))
        self.register_buffer("out_mu", torch.zeros(self.n_gauss))
        self.register_buffer("out_std", torch.ones(self.n_gauss))
        self.register_buffer("cost_log_pw", torch.tensor(0.0))
        self.register_buffer("elites", torch.arange(self.elite_k, dtype=torch.long))

    def _set_norm(self, x, y):
        self.in_mu = x.mean(0)
        self.in_std = x.std(0).clamp_min(1e-6)
        self.out_mu = y.mean(0)
        self.out_std = y.std(0).clamp_min(1e-6)

    def _bound_logvar(self, logvar):
        view_shape = (*([1] * (logvar.ndim - 1)), -1)
        max_lv = self.max_logvar.view(view_shape)
        min_lv = torch.minimum(self.min_logvar.view(view_shape), max_lv - 0.1)
        logvar = max_lv - F.softplus(max_lv - logvar)
        return min_lv + F.softplus(logvar - min_lv)

    def _inputs(self, obs, act):
        return (torch.cat([obs, act], -1) - self.in_mu) / self.in_std

    def _targets(self, obs, next_obs, rew):
        return torch.cat([next_obs[..., -self.pred_dim:] - obs[..., -self.pred_dim:], rew[..., None]], -1)

    def _loss(self, mu, logvar, cost_logit, done_logit, yn, cost, done, cost_pw, mask=None):
        nll = ((mu - yn) ** 2) * torch.exp(-logvar) + logvar
        if self.rew_weight != 1.0:
            w = torch.ones_like(nll)
            w[..., -1] = self.rew_weight
            nll = nll * w
        bce_c = F.binary_cross_entropy_with_logits(cost_logit, cost, pos_weight=cost_pw, reduction="none")
        bce_d = F.binary_cross_entropy_with_logits(done_logit, done, reduction="none")
        if mask is not None:
            denom = mask.sum().clamp_min(1.0)
            nll_loss = (nll.mean(-1) * mask).sum() / denom
            bce_loss = ((bce_c + bce_d) * mask).sum() / denom
        else:
            nll_loss = nll.mean()
            bce_loss = (bce_c + bce_d).mean()
        return nll_loss + bce_loss + 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())

    def _decode_step(self, obs, mu, logvar, cost_logit, done_logit, sample=True):
        """Decode [E, B, ...] member predictions into next_obs, reward, calibrated cost_p, done_p, u."""
        u = mu[..., :self.pred_dim].var(0).mean(-1)
        epick = self.elites[torch.randint(len(self.elites), (len(obs),), device=obs.device)]
        rows = torch.arange(len(obs), device=obs.device)
        y = mu[epick, rows]
        if sample:
            y = y + torch.randn_like(y) * torch.exp(0.5 * logvar[epick, rows])
        y = y * self.out_std + self.out_mu
        last_frame = obs[:, -self.pred_dim:]
        next_frame = torch.nan_to_num(last_frame + y[:, :self.pred_dim], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        if self.obs_dim > self.pred_dim:
            next_obs = torch.cat([obs[:, self.pred_dim:], next_frame], dim=-1)
        else:
            next_obs = next_frame
        rew = torch.nan_to_num(y[:, -1], nan=0.0, posinf=10.0, neginf=-5.0).clamp(-5.0, 10.0)
        u = torch.nan_to_num(u, nan=0.0, posinf=1e3, neginf=0.0).clamp(0.0, 1e3)
        # Debias pos_weight shift (logit_biased - log(pos_weight)) so cost_p >= 0.5 matches true posterior.
        cost_p = torch.sigmoid(cost_logit - self.cost_log_pw).mean(0)
        done_p = torch.sigmoid(done_logit).mean(0)
        return next_obs, rew, cost_p, done_p, u

    @staticmethod
    def _pos_weight(targets, cap=10.0):
        pos = targets.sum().clamp_min(1.0)
        return ((1.0 - targets).sum() / pos).clamp(1.0, cap)

    @staticmethod
    def _recency_bootstrap(train_idx, n_members, is_recent, recent_frac, device):
        """Build [E, len(train_idx)] bootstrap index rows mixing recent on-policy and historical samples."""
        n = len(train_idx)
        if is_recent is None or recent_frac <= 0.0:
            return train_idx[torch.randint(n, (n_members, n), device=device)]
        rec = train_idx[is_recent[train_idx]]
        if len(rec) < 64:
            return train_idx[torch.randint(n, (n_members, n), device=device)]
        n_rec = int(round(recent_frac * n))
        n_hist = n - n_rec
        rec_pick = rec[torch.randint(len(rec), (n_members, n_rec), device=device)]
        hist_pick = train_idx[torch.randint(n, (n_members, n_hist), device=device)]
        return torch.cat([rec_pick, hist_pick], dim=1)


class Ensemble(_BaseEnsemble):
    """Vectorized MLP ensemble dynamics model."""

    def __init__(self, obs_dim, act_dim, n_members=7, hidden=512, n_layers=4, elite_k=5,
                 raw_obs_dim=None, rew_weight=2.0):
        super().__init__(obs_dim, act_dim, n_members=n_members, elite_k=elite_k,
                         raw_obs_dim=raw_obs_dim, rew_weight=rew_weight)
        dims = [obs_dim + act_dim] + [hidden] * n_layers
        self.layers = nn.ModuleList(EnsembleLinear(n_members, i, o) for i, o in zip(dims[:-1], dims[1:]))
        self.head = EnsembleLinear(n_members, hidden, 2 * self.n_gauss + 2)

    def _forward(self, x):  # x: [E, N, d]
        h = x.clamp(-20.0, 20.0)
        for layer in self.layers:
            h = F.silu(layer(h))
        out = self.head(h)
        mu, logvar = out[..., :self.n_gauss], out[..., self.n_gauss:2 * self.n_gauss]
        return mu, self._bound_logvar(logvar), out[..., -2], out[..., -1]

    def fit(self, data, optimizer, batch_size=512, holdout_frac=0.1, max_epochs=25, max_updates=None,
            patience=6, max_holdout=5000, recent_frac=0.5):
        device = next(self.parameters()).device
        x = torch.cat([data["obs"], data["act"]], -1).to(device)
        y = self._targets(data["obs"], data["next_obs"], data["rew"]).to(device)
        cost, done = data["cost"].to(device), data["done"].to(device)
        is_recent = data.get("is_recent")
        if is_recent is not None:
            is_recent = is_recent.to(device)

        n = len(x)
        perm = torch.randperm(n, device=device)
        n_hold = min(int(holdout_frac * n), max_holdout)
        hold, train = perm[:n_hold], perm[n_hold:]
        self._set_norm(x[train], y[train])
        xn, yn = (x - self.in_mu) / self.in_std, (y - self.out_mu) / self.out_std
        cost_pw = self._pos_weight(cost[train], 10.0)
        self.cost_log_pw.fill_(math.log(float(cost_pw)))

        boot = self._recency_bootstrap(train, self.n_members, is_recent, recent_frac, device)
        best, best_state, best_members, bad, updates = np.inf, None, None, 0, 0
        for epoch in range(max_epochs):
            order = boot[:, torch.randperm(boot.shape[1], device=device)]
            for start in range(0, order.shape[1], batch_size):
                idx = order[:, start:start + batch_size]
                mu, logvar, c_log, d_log = self._forward(xn[idx])
                loss = self._loss(mu, logvar, c_log, d_log, yn[idx], cost[idx], done[idx], cost_pw)
                if not torch.isfinite(loss):
                    continue
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 10.0)
                optimizer.step()
                updates += 1
            member_mse = self._holdout_member_mse(xn[hold], yn[hold]) if n_hold else torch.zeros(self.n_members, device=device)
            hold_mse = float(member_mse.mean().item())
            if hold_mse < best - 1e-4:
                best, bad, best_members = hold_mse, 0, member_mse.detach()
                best_state = {k: v.clone() for k, v in self.state_dict().items()}
            else:
                bad += 1
            if bad >= patience or (max_updates and updates >= max_updates):
                break
        if best_state is not None:
            self.load_state_dict(best_state)
        if best_members is not None:
            self.elites = torch.argsort(best_members)[:self.elite_k]
        return dict(holdout_mse=best, epochs=epoch + 1, updates=updates)

    @torch.no_grad()
    def _holdout_member_mse(self, xn, yn):
        mu, _, _, _ = self._forward(xn.expand(self.n_members, -1, -1))
        return ((mu - yn) ** 2).mean(dim=(1, 2))

    @torch.no_grad()
    def step(self, obs, act, sample=True):
        x = self._inputs(obs, act).expand(self.n_members, -1, -1)
        mu, logvar, c_log, d_log = self._forward(x)
        return self._decode_step(obs, mu, logvar, c_log, d_log, sample=sample)


class _GRUMember(nn.Module):
    def __init__(self, in_dim, hidden, n_gauss):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2 * n_gauss + 2)

    def forward(self, x, h=None):  # x: [B, L, d]
        emb = F.silu(self.proj(x))
        out, h_next = self.gru(emb, h)
        return self.head(out + emb), h_next


class GRUEnsemble(_BaseEnsemble):
    """Recurrent ensemble dynamics model: warms up GRU hidden state over real context steps."""

    def __init__(self, obs_dim, act_dim, n_members=5, hidden=256, elite_k=4,
                 raw_obs_dim=None, rew_weight=2.0):
        super().__init__(obs_dim, act_dim, n_members=n_members, elite_k=elite_k,
                         raw_obs_dim=raw_obs_dim, rew_weight=rew_weight)
        self.hidden = hidden
        self.members = nn.ModuleList(
            _GRUMember(obs_dim + act_dim, hidden, self.n_gauss) for _ in range(n_members)
        )

    def _forward_seq(self, x):  # x: [E, B, L, d] -> mu/logvar [E, B, L, n_gauss]
        mus, lvs, cs, ds = [], [], [], []
        xc = x.clamp(-20.0, 20.0)
        for m_idx, member in enumerate(self.members):
            out, _ = member(xc[m_idx])
            mu, lv = out[..., :self.n_gauss], self._bound_logvar(out[..., self.n_gauss:2 * self.n_gauss])
            mus.append(mu)
            lvs.append(lv)
            cs.append(out[..., -2])
            ds.append(out[..., -1])
        return torch.stack(mus), torch.stack(lvs), torch.stack(cs), torch.stack(ds)

    def fit_sequences(self, seq_data, optimizer, batch_size=128, holdout_frac=0.1, max_epochs=25,
                      max_updates=None, patience=6, recent_frac=0.5):
        device = next(self.parameters()).device
        obs, act = seq_data["obs"].to(device), seq_data["act"].to(device)
        next_obs, rew = seq_data["next_obs"].to(device), seq_data["rew"].to(device)
        cost, done = seq_data["cost"].to(device), seq_data["done"].to(device)
        mask = seq_data["mask"].to(device)  # [N_seq, L]
        is_recent = seq_data.get("is_recent")
        if is_recent is not None:
            is_recent = is_recent.to(device)

        x = torch.cat([obs, act], -1)  # [N_seq, L, d_in]
        y = self._targets(obs, next_obs, rew)  # [N_seq, L, n_gauss]
        n = len(x)
        perm = torch.randperm(n, device=device)
        n_hold = min(max(1, int(holdout_frac * n)), 512) if n > 10 else 0
        hold, train = perm[:n_hold], perm[n_hold:]

        tr_m = mask[train].bool()
        self._set_norm(x[train][tr_m], y[train][tr_m])
        xn, yn = (x - self.in_mu) / self.in_std, (y - self.out_mu) / self.out_std
        cost_pw = self._pos_weight(cost[train][tr_m], 10.0)
        self.cost_log_pw.fill_(math.log(float(cost_pw)))

        boot = self._recency_bootstrap(train, self.n_members, is_recent, recent_frac, device)
        best, best_state, best_members, bad, updates = np.inf, None, None, 0, 0
        for epoch in range(max_epochs):
            order = boot[:, torch.randperm(boot.shape[1], device=device)]
            for start in range(0, order.shape[1], batch_size):
                idx = order[:, start:start + batch_size]
                mu, lv, c_log, d_log = self._forward_seq(xn[idx])
                loss = self._loss(mu, lv, c_log, d_log, yn[idx], cost[idx], done[idx], cost_pw, mask=mask[idx])
                if not torch.isfinite(loss):
                    continue
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 10.0)
                optimizer.step()
                updates += 1
            member_mse = self._holdout_seq_mse(xn[hold], yn[hold], mask[hold]) if n_hold else torch.zeros(self.n_members, device=device)
            hold_mse = float(member_mse.mean().item())
            if hold_mse < best - 1e-4:
                best, bad, best_members = hold_mse, 0, member_mse.detach()
                best_state = {k: v.clone() for k, v in self.state_dict().items()}
            else:
                bad += 1
            if bad >= patience or (max_updates and updates >= max_updates):
                break
        if best_state is not None:
            self.load_state_dict(best_state)
        if best_members is not None:
            self.elites = torch.argsort(best_members)[:self.elite_k]
        return dict(holdout_mse=best, epochs=epoch + 1, updates=updates)

    @torch.no_grad()
    def _holdout_seq_mse(self, xn, yn, mask):
        mu, _, _, _ = self._forward_seq(xn.expand(self.n_members, -1, -1, -1))
        err = ((mu - yn) ** 2).mean(-1) * mask  # [E, B, L]
        return err.sum(dim=(1, 2)) / mask.sum().clamp_min(1.0)

    @torch.no_grad()
    def encode_context(self, ctx_obs, ctx_act, ctx_mask=None):
        """Warm up per-member GRU hidden states `[E, B, hidden]` on real trajectory prefixes."""
        B, K, _ = ctx_obs.shape
        device = ctx_obs.device
        x = self._inputs(ctx_obs, ctx_act).clamp(-20.0, 20.0)
        h_all = torch.zeros(self.n_members, B, self.hidden, device=device)
        for k in range(K):
            valid = ctx_mask[:, k:k + 1] if ctx_mask is not None else torch.ones(B, 1, device=device)
            step_x = x[:, k:k + 1, :]
            next_hs = []
            for m_idx, member in enumerate(self.members):
                _, h_next = member(step_x, h_all[m_idx:m_idx + 1])
                next_hs.append(h_next[0] * valid)
            h_all = torch.stack(next_hs)
        return h_all

    @torch.no_grad()
    def step(self, obs, act, hidden=None, sample=True):
        B = len(obs)
        x = self._inputs(obs, act).clamp(-20.0, 20.0).unsqueeze(1)  # [B, 1, d_in]
        if hidden is None:
            hidden = torch.zeros(self.n_members, B, self.hidden, device=obs.device)
        mus, lvs, cs, ds, next_hs = [], [], [], [], []
        for m_idx, member in enumerate(self.members):
            out, h_next = member(x, hidden[m_idx:m_idx + 1])
            out = out[:, 0]
            mus.append(out[..., :self.n_gauss])
            lvs.append(self._bound_logvar(out[..., self.n_gauss:2 * self.n_gauss]))
            cs.append(out[..., -2])
            ds.append(out[..., -1])
            next_hs.append(h_next[0])
        mu, lv = torch.stack(mus), torch.stack(lvs)
        c_log, d_log = torch.stack(cs), torch.stack(ds)
        return self._decode_step(obs, mu, lv, c_log, d_log, sample=sample), torch.stack(next_hs)
