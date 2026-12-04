"""SAC-Lagrangian with optional model-based imagination (MLP / GRU ensemble): the GATE-SAC learner.

Subclasses SB3's SAC and overrides `train()`; SB3 still provides the actor, twin critics, entropy
tuning, environment loop, logging and checkpointing. Added on top:

* cost critic Q_c (twin, pessimistic max) trained AND queried strictly on real transitions, clamped >= 0
* PID-capable Lagrange multiplier lambda_c, frozen during warmup and updated in consistent episode/km units
* actor loss  alpha*log pi - min Q + lambda_c * clamp(Q_c, 0, 1/(1-gamma)) + beta * ||pi(s_real) - pi_BC(s_real)||^2
* BC warm start: actor initialized from BC and frozen for `warmup_updates`, annealed down to `bc_reg_min`
* optional MLP or GRU world-model ensemble + gated/penalized imagined rollouts mixed via tapered `real_ratio`.
"""
from collections import deque
from pathlib import Path

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, FlattenExtractor
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.sac.policies import SACPolicy

from gate_sac.agents.rollout import RolloutConfig, UncertaintyReference, imagine
from gate_sac.models.ensemble import Ensemble, GRUEnsemble


class GRUFeaturesExtractor(BaseFeaturesExtractor):
    """Encode stacked frames `[B, stack * raw_dim]` with GRU history + newest-frame residual skip."""

    def __init__(self, observation_space, features_dim=256, frame_stack=3):
        super().__init__(observation_space, features_dim)
        total_dim = int(observation_space.shape[0])
        self.frame_stack = max(1, int(frame_stack))
        if total_dim % self.frame_stack != 0:
            raise ValueError(f"obs dim {total_dim} is not divisible by frame_stack {self.frame_stack}")
        self.raw_dim = total_dim // self.frame_stack
        self.proj = nn.Linear(self.raw_dim, features_dim)
        self.norm = nn.LayerNorm(features_dim)
        self.gru = nn.GRU(features_dim, features_dim, batch_first=True)
        self.out = nn.Linear(2 * features_dim, features_dim)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        seq = observations.reshape(observations.shape[0], self.frame_stack, self.raw_dim)
        emb = self.norm(F.silu(self.proj(seq)))
        _, h_n = self.gru(emb)
        return F.silu(self.out(th.cat([emb[:, -1], h_n[-1]], dim=-1)))


class GRUSACPolicy(SACPolicy):
    """Use GRUFeaturesExtractor on the actor while keeping twin critics as FlattenExtractor MLPs."""

    def make_critic(self, features_extractor=None):
        return super().make_critic(features_extractor=FlattenExtractor(self.observation_space))


class CostReplayBuffer(ReplayBuffer):
    """SB3 replay buffer that tracks per-step cost, recency indices, and episode-safe sequences."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.costs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        self.costs[self.pos] = np.array([info.get("cost", 0.0) for info in infos])
        super().add(obs, next_obs, action, reward, done, infos)

    def size_(self):
        return self.buffer_size if self.full else self.pos

    def recent_mask(self, recent_window):
        """Boolean array `[size_()]` marking the most recent `recent_window` inserted transitions."""
        n = self.size_()
        mask = np.zeros(n, dtype=bool)
        if n == 0 or recent_window <= 0:
            return mask
        k = min(int(recent_window), n)
        idx = (self.pos - 1 - np.arange(k)) % n
        mask[idx] = True
        return mask

    def sample_indices(self, batch_size, recent_frac=0.0, recent_window=50000):
        n = self.size_()
        if recent_frac <= 0.0 or recent_window <= 0:
            return np.random.randint(0, n, size=batch_size)
        rec = np.flatnonzero(self.recent_mask(recent_window))
        if len(rec) == 0:
            return np.random.randint(0, n, size=batch_size)
        n_rec = int(round(recent_frac * batch_size))
        pick_rec = rec[np.random.randint(0, len(rec), size=n_rec)]
        pick_all = np.random.randint(0, n, size=batch_size - n_rec)
        return np.concatenate([pick_rec, pick_all])

    def all_data(self, device, recent_window=0, idx=None):
        """Stored real transitions (all, or indexed subset `idx`), for fitting the MLP world model."""
        sel = slice(0, self.size_()) if idx is None else idx
        t = lambda x: th.as_tensor(x[sel, 0], dtype=th.float32, device=device)
        done = self.dones[sel, 0] * (1 - self.timeouts[sel, 0])
        out = dict(obs=t(self.observations), act=t(self.actions), rew=t(self.rewards), cost=t(self.costs),
                   next_obs=t(self.next_observations), done=th.as_tensor(done, dtype=th.float32, device=device))
        if recent_window > 0:
            rmask = self.recent_mask(recent_window)
            out["is_recent"] = th.as_tensor(rmask if idx is None else rmask[idx], dtype=th.bool, device=device)
        return out

    def gather_sequences(self, anchors, seq_len, device):
        """Build intra-episode contiguous windows ending at `anchors`, left-masked at episode boundaries."""
        n = self.size_()
        m = len(anchors)
        win_idx = np.zeros((m, seq_len), dtype=np.int64)
        valid = np.zeros((m, seq_len), dtype=np.float32)
        win_idx[:, -1] = anchors
        valid[:, -1] = 1.0
        for k in range(seq_len - 2, -1, -1):
            nxt = win_idx[:, k + 1]
            prv = (nxt - 1) % n
            ok = valid[:, k + 1] > 0.5
            # Stop crossing either an episode boundary (dones=1) or the ring-buffer write cursor seam.
            ok &= (nxt != self.pos) if self.full else (nxt > 0)
            ok &= ~(self.dones[prv, 0] > 0.5)
            win_idx[:, k] = np.where(ok, prv, nxt)
            valid[:, k] = ok.astype(np.float32)

        def gather(arr):
            x = th.as_tensor(arr[win_idx, 0], dtype=th.float32, device=device)
            return x * th.as_tensor(valid, dtype=th.float32, device=device)[..., None]

        done_all = (self.dones[:n, 0] * (1 - self.timeouts[:n, 0]))
        done_t = th.as_tensor(done_all[win_idx], dtype=th.float32, device=device)
        return dict(
            obs=gather(self.observations),
            act=gather(self.actions),
            next_obs=gather(self.next_observations),
            rew=th.as_tensor(self.rewards[win_idx, 0], dtype=th.float32, device=device) * th.as_tensor(valid, device=device),
            cost=th.as_tensor(self.costs[win_idx, 0], dtype=th.float32, device=device) * th.as_tensor(valid, device=device),
            done=done_t * th.as_tensor(valid, device=device),
            mask=th.as_tensor(valid, dtype=th.float32, device=device),
        )

    def sample_lag(self, batch_size, gamma, device, recent_frac=0.0, recent_window=0):
        idx = self.sample_indices(batch_size, recent_frac=recent_frac, recent_window=recent_window)
        t = lambda x: th.as_tensor(x[idx, 0], dtype=th.float32, device=device)
        done = self.dones[idx, 0] * (1 - self.timeouts[idx, 0])
        return dict(obs=t(self.observations), act=t(self.actions), rew=t(self.rewards), cost=t(self.costs),
                    boot_obs=t(self.next_observations),
                    disc=th.as_tensor(gamma * (1 - done), dtype=th.float32, device=device))


class SACLag(SAC):

    def __init__(
        self,
        policy,
        env,
        *,
        # safety layer
        lagrangian=True,
        cost_budget=0.15,
        cost_budget_type="episode",  # "episode" (matches Q_c scale [0, 1]) or "km"
        lambda_init=0.0,
        lambda_lr=0.05,
        lambda_max=50.0,
        lambda_kp=0.5,
        lambda_kd=0.0,
        cost_window=20,
        # BC fine-tuning
        bc_actor_path=None,
        warmup_updates=5000,
        critic_pretrain_updates=3000,
        bc_reg=1.0,
        bc_reg_min=0.05,
        bc_reg_anneal_updates=75_000,
        bc_scale_by_q=True,
        gru_policy=False,
        frame_stack=1,
        # model-based
        use_model=False,
        model_type="mlp",  # "mlp" or "gru"
        n_members=7,
        elite_k=5,
        model_hidden=512,
        model_layers=4,
        model_train_freq=250,
        model_init_updates=30000,
        model_max_updates=10000,
        model_recent_window=50000,
        model_recent_frac=0.5,
        model_pool_size=150000,
        rollout_recent_frac=0.7,
        real_ratio=0.5,
        real_ratio_final=0.85,
        real_ratio_anneal_start=50000,
        seq_len=10,
        ctx_len=4,
        gru_pool_size=8192,
        rollout=None,
        **kwargs,
    ):
        kwargs.setdefault("replay_buffer_class", CostReplayBuffer)
        self.lagrangian = lagrangian
        self.cost_budget = cost_budget
        self.cost_budget_type = cost_budget_type
        self.lambda_c = lambda_init
        self._lam_i = lambda_init
        self._prev_cost_err = 0.0
        self.lambda_lr, self.lambda_max = lambda_lr, lambda_max
        self.lambda_kp, self.lambda_kd = lambda_kp, lambda_kd
        self.cost_window = cost_window

        self.bc_actor_path, self.warmup_updates = bc_actor_path, warmup_updates
        self.critic_pretrain_updates = critic_pretrain_updates
        self.bc_reg, self.bc_reg_min, self.bc_reg_anneal_updates = bc_reg, bc_reg_min, bc_reg_anneal_updates
        self.bc_scale_by_q = bc_scale_by_q
        self.gru_policy, self.frame_stack = gru_policy, frame_stack

        self.use_model, self.model_type = use_model, model_type
        self.n_members, self.elite_k = n_members, elite_k
        self.model_hidden, self.model_layers = model_hidden, model_layers
        self.model_train_freq = model_train_freq
        self.model_init_updates, self.model_max_updates = model_init_updates, model_max_updates
        self.model_recent_window, self.model_recent_frac = model_recent_window, model_recent_frac
        self.model_pool_size = model_pool_size
        self.rollout_recent_frac = rollout_recent_frac
        self.real_ratio, self.real_ratio_final = real_ratio, real_ratio_final
        self.real_ratio_anneal_start = real_ratio_anneal_start
        self.seq_len, self.ctx_len = seq_len, ctx_len
        self.gru_pool_size = gru_pool_size
        self.rollout_cfg = RolloutConfig(**(rollout or {}))
        super().__init__(policy, env, **kwargs)

    # ------------------------------------------------------------------ setup
    def _setup_model(self):
        super()._setup_model()
        # Use Identity/shared feature extraction or full obs space consistently for Q_c.
        make_critic = lambda: self.policy.make_critic(features_extractor=None).to(self.device)
        self.cost_critic, self.cost_critic_target = make_critic(), make_critic()
        self.cost_critic_target.load_state_dict(self.cost_critic.state_dict())
        self.cost_critic_target.set_training_mode(False)
        self.cost_critic.optimizer = th.optim.Adam(self.cost_critic.parameters(), lr=self.lr_schedule(1))

        self.bc_actor = None
        if self.bc_actor_path:
            from gate_sac.bc.train_bc import load_bc_actor
            bc_actor = load_bc_actor(self.bc_actor_path, self.device)
            self.actor.load_state_dict(bc_actor.state_dict())
            self.bc_actor = bc_actor

        self.ensemble = None
        if self.use_model:
            obs_dim = int(self.observation_space.shape[0])
            act_dim = int(self.action_space.shape[0])
            raw_obs_dim = getattr(self.env, "raw_obs_dim", None)
            if raw_obs_dim is None and hasattr(self.env, "envs") and self.env.envs:
                e0 = self.env.envs[0]
                raw_obs_dim = getattr(e0, "raw_obs_dim", None) or getattr(e0.unwrapped, "raw_obs_dim", None)
            if raw_obs_dim is None and self.frame_stack > 1 and obs_dim % self.frame_stack == 0:
                raw_obs_dim = obs_dim // self.frame_stack
            if self.model_type == "gru":
                self.ensemble = GRUEnsemble(
                    obs_dim, act_dim, n_members=self.n_members, hidden=self.model_hidden,
                    elite_k=self.elite_k, raw_obs_dim=raw_obs_dim,
                ).to(self.device)
            else:
                self.ensemble = Ensemble(
                    obs_dim, act_dim, n_members=self.n_members, hidden=self.model_hidden,
                    n_layers=self.model_layers, elite_k=self.elite_k, raw_obs_dim=raw_obs_dim,
                ).to(self.device)
            self.ensemble_opt = th.optim.Adam(self.ensemble.parameters(), lr=1e-3, weight_decay=1e-5)
            self.unc_ref = UncertaintyReference(self.rollout_cfg.gate_percentile, self.rollout_cfg.ref_ema)
        self.imagined = None
        self._last_model_step = -np.inf
        self._episodes = deque(maxlen=self.cost_window)
        self._n_demos = 0

    def _excluded_save_params(self):
        return super()._excluded_save_params() + [
            "cost_critic", "cost_critic_target", "bc_actor", "ensemble", "ensemble_opt", "unc_ref", "imagined",
            "_episodes", "bc_actor_path", "_n_demos"]

    def _get_torch_save_params(self):
        state_dicts, variables = super()._get_torch_save_params()
        return state_dicts + ["cost_critic", "cost_critic_target", "cost_critic.optimizer"], variables

    def load_demos(self, demos):
        """Seed the real buffer with demonstration transitions (dict of arrays from bc.collect)."""
        for i in range(len(demos["obs"])):
            info = dict(cost=float(demos["cost"][i]), **{"TimeLimit.truncated": bool(demos["truncated"][i])})
            done = bool(demos["terminated"][i] or demos["truncated"][i])
            self.replay_buffer.add(demos["obs"][i:i + 1], demos["next_obs"][i:i + 1], demos["action"][i:i + 1],
                                   demos["reward"][i:i + 1], np.array([done]), [info])
        self._n_demos = self.replay_buffer.size_()

    def save_resume(self, resume_dir):
        """Persist lightweight state + post-demo RL transitions so preempted jobs can resume."""
        d = Path(resume_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.save(d / "model")
        rb = self.replay_buffer
        if rb.full:
            sel = np.concatenate([np.arange(rb.pos, rb.buffer_size), np.arange(0, rb.pos)])
        else:
            sel = slice(min(self._n_demos, rb.pos), rb.pos)
        np.savez(
            d / "rl_tail.npz",
            wrapped=np.array([rb.full]),
            obs=rb.observations[sel, 0],
            next_obs=rb.next_observations[sel, 0],
            action=rb.actions[sel, 0],
            reward=rb.rewards[sel, 0],
            cost=rb.costs[sel, 0],
            done=rb.dones[sel, 0],
            timeout=rb.timeouts[sel, 0],
        )
        state = dict(
            lambda_c=self.lambda_c, _lam_i=self._lam_i, _prev_cost_err=self._prev_cost_err,
            _last_model_step=self._last_model_step, episodes=list(self._episodes), n_demos=self._n_demos,
        )
        if self.ensemble is not None:
            state["ensemble"] = self.ensemble.state_dict()
            state["ensemble_opt"] = self.ensemble_opt.state_dict()
            state["unc_ref"] = (self.unc_ref.median, self.unc_ref.threshold)
        if self.imagined is not None:
            state["imagined"] = {k: v.detach().cpu() for k, v in self.imagined.items()}
        th.save(state, d / "state.pt")

    def load_resume(self, resume_dir):
        """Restore world model, Lagrange controller, and online RL transitions from `save_resume()`."""
        d = Path(resume_dir)
        state = th.load(d / "state.pt", map_location=self.device, weights_only=False)
        self.lambda_c = state["lambda_c"]
        self._lam_i = state["_lam_i"]
        self._prev_cost_err = state["_prev_cost_err"]
        self._last_model_step = state["_last_model_step"]
        self._episodes = deque(state["episodes"], maxlen=self.cost_window)
        self._n_demos = state["n_demos"]
        if self.ensemble is not None and "ensemble" in state:
            self.ensemble.load_state_dict(state["ensemble"])
            self.ensemble_opt.load_state_dict(state["ensemble_opt"])
            self.unc_ref.median, self.unc_ref.threshold = state["unc_ref"]
        if "imagined" in state:
            self.imagined = {k: v.to(self.device) for k, v in state["imagined"].items()}
        tail = dict(np.load(d / "rl_tail.npz"))
        if bool(tail["wrapped"][0]):
            self.replay_buffer.reset()
        for i in range(len(tail["obs"])):
            info = {"cost": float(tail["cost"][i]), "TimeLimit.truncated": bool(tail["timeout"][i] > 0.5)}
            self.replay_buffer.add(
                tail["obs"][i:i + 1], tail["next_obs"][i:i + 1], tail["action"][i:i + 1],
                tail["reward"][i:i + 1], np.array([bool(tail["done"][i] > 0.5)]), [info],
            )

    # ------------------------------------------------------- lagrangian (real data)
    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos):
        super()._store_transition(replay_buffer, buffer_action, new_obs, reward, dones, infos)
        for info in infos:
            ep = info.get("ep_metrics")
            if ep is None:
                continue
            self._episodes.append(ep)
            for k in ["ret", "cost", "success", "crash", "out_of_road", "route_completion", "avg_speed_kmh"]:
                self.logger.record_mean(f"episode/{k}", ep[k])
            km = sum(e["km"] for e in self._episodes)
            cost_sum = sum(e["cost"] for e in self._episodes)
            cost_per_km = cost_sum / max(km, 1e-6)
            cost_per_ep = cost_sum / len(self._episodes)
            self.logger.record("episode/cost_per_km_window", cost_per_km)
            self.logger.record("episode/cost_per_ep_window", cost_per_ep)
            if self.lagrangian and self._n_updates >= self.warmup_updates:
                metric = cost_per_ep if self.cost_budget_type == "episode" else cost_per_km
                err = metric - self.cost_budget
                self._lam_i = float(np.clip(self._lam_i + self.lambda_lr * err, 0.0, self.lambda_max))
                d_err = max(0.0, err - self._prev_cost_err)
                self.lambda_c = float(np.clip(
                    self._lam_i + self.lambda_kp * max(0.0, err) + self.lambda_kd * d_err,
                    0.0, self.lambda_max,
                ))
                self._prev_cost_err = err

    # ------------------------------------------------------------ world model
    def _rl_recent_window(self):
        """Restrict recency window to newly collected RL steps so seeded demos aren't marked recent."""
        if self.num_timesteps <= 0:
            return int(self.model_recent_window)
        return min(int(self.model_recent_window), int(self.num_timesteps))

    def _sample_real(self, batch_size):
        win = self._rl_recent_window() if self.num_timesteps >= 256 else 0
        return self.replay_buffer.sample_lag(
            batch_size, self.gamma, self.device, recent_frac=0.5 if win else 0.0, recent_window=win
        )

    def _refresh_imagination(self):
        max_up = self.model_init_updates if self._last_model_step < 0 else self.model_max_updates
        n = self.replay_buffer.size_()
        recent_win = self._rl_recent_window()
        if self.model_type == "gru":
            pool_size = min(n, int(self.gru_pool_size))
            anchors = self.replay_buffer.sample_indices(
                pool_size, recent_frac=self.model_recent_frac, recent_window=recent_win
            )
            seq_data = self.replay_buffer.gather_sequences(anchors, self.seq_len, self.device)
            seq_data["is_recent"] = th.as_tensor(
                self.replay_buffer.recent_mask(recent_win)[anchors], dtype=th.bool, device=self.device
            )
            fit = self.ensemble.fit_sequences(
                seq_data, self.ensemble_opt, max_updates=max_up, recent_frac=self.model_recent_frac
            )
            start_idx = self.replay_buffer.sample_indices(
                self.rollout_cfg.batch_size, recent_frac=self.rollout_recent_frac, recent_window=recent_win
            )
            start = th.as_tensor(self.replay_buffer.observations[start_idx, 0], dtype=th.float32, device=self.device)
            if self.ctx_len > 0:
                ctx = self.replay_buffer.gather_sequences(start_idx, self.ctx_len + 1, self.device)
                context = (ctx["obs"][:, :-1], ctx["act"][:, :-1], ctx["mask"][:, :-1])
            else:
                context = None
        else:
            fit_idx = None
            if self._last_model_step >= 0 and n > self.model_pool_size:
                fit_idx = self.replay_buffer.sample_indices(
                    self.model_pool_size, recent_frac=self.model_recent_frac, recent_window=recent_win
                )
            data = self.replay_buffer.all_data(self.device, recent_window=recent_win, idx=fit_idx)
            fit = self.ensemble.fit(
                data, self.ensemble_opt, max_updates=max_up, recent_frac=self.model_recent_frac
            )
            start_idx = self.replay_buffer.sample_indices(
                self.rollout_cfg.batch_size, recent_frac=self.rollout_recent_frac, recent_window=recent_win
            )
            start = th.as_tensor(self.replay_buffer.observations[start_idx, 0], dtype=th.float32, device=self.device)
            context = None
        self.imagined, stats = imagine(
            self.ensemble, self.actor, start, self.rollout_cfg, self.unc_ref, self.gamma, context=context
        )
        for k, v in {**fit, **stats}.items():
            self.logger.record(f"model/{k}", v)
        self._last_model_step = self.num_timesteps

    def _current_real_ratio(self):
        if self.real_ratio_final is None or self.num_timesteps <= self.real_ratio_anneal_start:
            return self.real_ratio
        total = max(getattr(self, "_total_timesteps", 100000), self.real_ratio_anneal_start + 1)
        t = min(1.0, (self.num_timesteps - self.real_ratio_anneal_start) / (total - self.real_ratio_anneal_start))
        return self.real_ratio + t * (self.real_ratio_final - self.real_ratio)

    def _sample_batch(self, batch_size):
        if self.imagined is None or len(self.imagined["obs"]) < batch_size:
            return self._sample_real(batch_size), True
        n_real = max(1, min(batch_size, int(round(self._current_real_ratio() * batch_size))))
        real = self._sample_real(n_real)
        if n_real >= batch_size:
            return real, True
        idx = th.randint(len(self.imagined["obs"]), (batch_size - n_real,), device=self.device)
        return {k: th.cat([real[k], self.imagined[k][idx]]) for k in real}, False

    # ------------------------------------------------------------------ train
    def _current_ent_coef(self):
        if self.ent_coef_optimizer is not None:
            return th.exp(self.log_ent_coef.detach())
        return self.ent_coef_tensor

    def _update_critics(self, b, real_b, ent_coef, qc_max, tau=None):
        """One Bellman backup step for reward critics (real+imagined) and cost critics (real-only)."""
        rew, disc = b["rew"][:, None], b["disc"][:, None]
        r_cost, r_disc = real_b["cost"][:, None], real_b["disc"][:, None]
        with th.no_grad():
            next_a, next_logp = self.actor.action_log_prob(b["boot_obs"])
            next_logp = next_logp.reshape(-1, 1).clamp(-20.0, 10.0)
            next_q = th.min(th.cat(self.critic_target(b["boot_obs"], next_a), 1), 1, keepdim=True)[0]
            target_q = rew + disc * (next_q - ent_coef * next_logp)
            real_next_a, _ = self.actor.action_log_prob(real_b["boot_obs"])
            next_qc = th.max(th.cat(self.cost_critic_target(real_b["boot_obs"], real_next_a), 1), 1, keepdim=True)[0].clamp(0.0, qc_max)
            target_qc = r_cost + r_disc * next_qc

        critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in self.critic(b["obs"], b["act"]))
        self.critic.optimizer.zero_grad()
        critic_loss.backward()
        th.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic.optimizer.step()

        cost_critic_loss = 0.5 * sum(F.mse_loss(q, target_qc) for q in self.cost_critic(real_b["obs"], real_b["act"]))
        self.cost_critic.optimizer.zero_grad()
        cost_critic_loss.backward()
        th.nn.utils.clip_grad_norm_(self.cost_critic.parameters(), 10.0)
        self.cost_critic.optimizer.step()

        t = self.tau if tau is None else tau
        polyak_update(self.critic.parameters(), self.critic_target.parameters(), t)
        polyak_update(self.cost_critic.parameters(), self.cost_critic_target.parameters(), t)
        return critic_loss.item(), cost_critic_loss.item()

    def _pretrain_critics(self, n_updates, batch_size):
        """Warm up twin Q and Q_c on seeded demos against the frozen BC policy before step 1."""
        self.policy.set_training_mode(True)
        ent_coef = self._current_ent_coef()
        qc_max = 1.0 / (1.0 - self.gamma)
        pretrain_tau = max(float(self.tau), 0.02)
        for _ in range(n_updates):
            real_b = self.replay_buffer.sample_lag(batch_size, self.gamma, self.device)
            self._update_critics(real_b, real_b, ent_coef, qc_max, tau=pretrain_tau)

    def learn(self, *args, **kwargs):
        if (
            self.critic_pretrain_updates > 0
            and self._n_updates == 0
            and self.bc_actor is not None
            and self.replay_buffer.size_() >= self.batch_size
        ):
            self._pretrain_critics(self.critic_pretrain_updates, self.batch_size)
        return super().learn(*args, **kwargs)

    def train(self, gradient_steps, batch_size=64):
        if self.use_model and self.num_timesteps - self._last_model_step >= self.model_train_freq:
            self._refresh_imagination()

        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.cost_critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        qc_max = 1.0 / (1.0 - self.gamma)
        logs = {k: [] for k in ["critic_loss", "cost_critic_loss", "actor_loss", "ent_coef", "q", "qc", "bc_loss"]}
        for _ in range(gradient_steps):
            b, is_pure_real = self._sample_batch(batch_size)
            # Ground BOTH cost critic updates and actor cost-critic queries strictly on real observations.
            real_b = b if is_pure_real else self._sample_real(batch_size)
            actor_frozen = self._n_updates < self.warmup_updates

            actions_pi, log_prob = self.actor.action_log_prob(b["obs"])
            log_prob = log_prob.reshape(-1, 1)
            if self.ent_coef_optimizer is not None and not actor_frozen:
                ent_coef_loss = -(self.log_ent_coef * (log_prob.clamp(-20.0, 10.0) + self.target_entropy).detach()).mean()
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()
                self.log_ent_coef.data.clamp_(-10.0, -1.5)
            ent_coef = self._current_ent_coef()

            c_loss, qc_loss = self._update_critics(b, real_b, ent_coef, qc_max)

            if not actor_frozen:
                q_pi = th.min(th.cat(self.critic(b["obs"], actions_pi), 1), 1, keepdim=True)[0]
                real_actions_pi = actions_pi if is_pure_real else self.actor.action_log_prob(real_b["obs"])[0]
                qc_pi = th.max(th.cat(self.cost_critic(real_b["obs"], real_actions_pi), 1), 1, keepdim=True)[0].clamp(0.0, qc_max)
                actor_loss = (ent_coef * log_prob.clamp(-20.0, 10.0) - q_pi).mean() + self.lambda_c * qc_pi.mean()
                beta = self._bc_beta()
                if beta > 0 and self.bc_actor is not None:
                    m_pi, ls_pi, _ = self.actor.get_action_dist_params(real_b["obs"])
                    with th.no_grad():
                        m_bc, ls_bc, _ = self.bc_actor.get_action_dist_params(real_b["obs"])
                    bc_loss = F.mse_loss(th.tanh(m_pi), th.tanh(m_bc)) + 0.05 * F.mse_loss(ls_pi, ls_bc.clamp(-4.0, -0.5))
                    q_scale = (q_pi.detach().abs().mean().clamp(1.0, 100.0) / 10.0) if self.bc_scale_by_q else 1.0
                    actor_loss = actor_loss + (beta * q_scale) * bc_loss
                    logs["bc_loss"].append(bc_loss.item())
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                th.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
                self.actor.optimizer.step()
                logs["actor_loss"].append(actor_loss.item())
                logs["q"].append(q_pi.mean().item())
                logs["qc"].append(qc_pi.mean().item())

            logs["critic_loss"].append(c_loss)
            logs["cost_critic_loss"].append(qc_loss)
            logs["ent_coef"].append(ent_coef.item())
            self._n_updates += 1

        for k, v in logs.items():
            if v:
                self.logger.record(f"train/{k}", np.mean(v))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/lambda_c", self.lambda_c)
        self.logger.record("train/bc_beta", self._bc_beta())
        self.logger.record("train/real_ratio", self._current_real_ratio())

    def _bc_beta(self):
        if self.bc_reg <= 0 or self.bc_reg_anneal_updates <= 0:
            return 0.0
        progress = min(1.0, max(0, self._n_updates - self.warmup_updates) / self.bc_reg_anneal_updates)
        return self.bc_reg_min + (self.bc_reg - self.bc_reg_min) * (1.0 - progress)
