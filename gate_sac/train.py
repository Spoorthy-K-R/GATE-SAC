"""Train one method of the experiment matrix (B1, B2, B3-H*, A1, A2, A3, G, G-GRU) for one seed.

    python -m gate_sac.train --config configs/g_gatesac.yaml --splits splits/waymo.json \
        --demos runs/demos.npz --bc runs/bc/actor.pt --seed 0 --out runs/G_s0

Checkpoints are written every `checkpoint_every` env steps; evaluate them with gate_sac.eval.evaluate
(MetaDrive allows one simulator per process, so evaluation runs in separate processes).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure

from gate_sac.agents.sac_lag import GRUSACPolicy, SACLag
from gate_sac.bc.train_bc import ACTOR_NET_ARCH
from gate_sac.data.splits import load_splits
from gate_sac.envs.scenario_env import GateEnv, deep_update, load_config


class _ResumeCheckpoint(CheckpointCallback):
    """Save periodic SB3 checkpoints plus lightweight resume state for preempted jobs."""

    def __init__(self, resume_dir, **kwargs):
        super().__init__(**kwargs)
        self.resume_dir = Path(resume_dir)

    def _on_step(self) -> bool:
        prev_calls = self.n_calls
        keep = super()._on_step()
        if prev_calls > 0 and self.n_calls % self.save_freq == 0:
            self.model.save_resume(self.resume_dir)
        return keep


def training_scenarios(splits, failure_frac):
    """Failure-set scenarios drawn with total probability `failure_frac`, the rest of train otherwise."""
    failure = [s for s in splits.get("failure", []) if s in set(splits["train"])]
    normal = [s for s in splits["train"] if s not in set(failure)]
    if not failure or not normal:
        return splits["train"], None
    probs = [failure_frac / len(failure)] * len(failure) + [(1 - failure_frac) / len(normal)] * len(normal)
    return failure + normal, probs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--demos")
    p.add_argument("--bc")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--total-steps", type=int)
    p.add_argument("--bc-init", choices=["true", "false"])
    p.add_argument("--resume", action="store_true", help="Resume from <out>/resume if present, or skip if finished")
    a = p.parse_args()

    cfg = load_config(a.config)
    tr = cfg["train"]
    total_steps = a.total_steps or tr["total_steps"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.resume and (out / "model_final.zip").exists():
        print(f"Already completed: {out / 'model_final.zip'} exists")
        return
    with open(out / "config.json", "w") as f:
        json.dump(dict(cfg=cfg, args=vars(a)), f, indent=1)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    splits = load_splits(a.splits)
    env = GateEnv(splits["data_dir"], seed=a.seed, env_config=cfg.get("env"))
    scenarios, probs = training_scenarios(splits, tr["failure_frac"])
    env.set_scenarios(scenarios, sequential=False, probs=probs)

    agent_cfg = dict(cfg["agent"])
    use_bc_init = tr.get("bc_init", True) if a.bc_init is None else (a.bc_init == "true")
    if use_bc_init:
        assert a.bc, "this config starts from BC: pass --bc"
        agent_cfg["bc_actor_path"] = a.bc
    else:
        agent_cfg.update(warmup_updates=0, bc_reg=0.0, bc_reg_min=0.0)
    agent_cfg["frame_stack"] = env.frame_stack

    qf_arch = tr.get("qf_arch", [512, 512])
    policy_kwargs = dict(net_arch=dict(pi=ACTOR_NET_ARCH, qf=qf_arch))
    policy_cls = "MlpPolicy"
    if agent_cfg.get("gru_policy", False):
        from gate_sac.agents.sac_lag import GRUFeaturesExtractor
        policy_cls = GRUSACPolicy
        policy_kwargs.update(
            features_extractor_class=GRUFeaturesExtractor,
            features_extractor_kwargs=dict(features_dim=256, frame_stack=env.frame_stack),
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""), flush=True)
    resume_dir = out / "resume"
    resuming = bool(a.resume and (resume_dir / "state.pt").exists() and (resume_dir / "model.zip").exists())
    if resuming:
        if (out / "progress.csv").exists():
            part = 1
            while (out / f"progress_part{part}.csv").exists():
                part += 1
            shutil.copy2(out / "progress.csv", out / f"progress_part{part}.csv")
        model = SACLag.load(resume_dir / "model.zip", env=env, device=device, bc_actor_path=agent_cfg.get("bc_actor_path"))
        if a.demos and tr.get("seed_buffer_with_demos", True):
            model.load_demos(dict(np.load(a.demos)))
        model.load_resume(resume_dir)
        remaining = max(0, total_steps - model.num_timesteps)
        print(f"Resuming {out} from step {model.num_timesteps} ({remaining} remaining)")
    else:
        model = SACLag(
            policy_cls, env, seed=a.seed, verbose=0, device=device,
            learning_starts=tr.get("learning_starts", 0),
            policy_kwargs=policy_kwargs,
            **cfg["sac"], **agent_cfg,
        )
        if a.demos and tr.get("seed_buffer_with_demos", True):
            model.load_demos(dict(np.load(a.demos)))
        remaining = total_steps

    model.set_logger(configure(str(out), ["csv", "tensorboard", "stdout"] if tr.get("stdout") else ["csv", "tensorboard"]))
    ckpt = _ResumeCheckpoint(resume_dir, save_freq=tr["checkpoint_every"], save_path=str(out), name_prefix="model")
    if remaining > 0:
        model.learn(total_timesteps=remaining, callback=ckpt, reset_num_timesteps=not resuming, log_interval=tr.get("log_interval", 10))
    model.save(out / "model_final")
    env.close()


if __name__ == "__main__":
    main()
