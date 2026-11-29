"""MetaDrive environments (ScenarioNet / Waymo + procedural Highway loop) with GATE-SAC rewards/costs.

Reward  r = progress + speed - lane_deviation (+ success bonus).  No crash penalty: crashes and
        leaving the road enter only through the cost signal c, handled by the Lagrangian cost critic.
Cost    c = 1 on vehicle/object/human crash or out-of-road (MetaDrive's built-in cost), else 0.

`GateEnv` wraps either `GateScenarioEnv` (Waymo / nuScenes) or `GateHighwayEnv` (`data_dir="highway"`
procedural curved highway loop `BIG_BLOCK_SEQUENCE-CC`), handles optional frame stacking, scenario
index sampling, and logs per-km + per-episode safety metrics in `info["ep_metrics"]`.
"""
from collections import deque
import copy
import pickle
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
from metadrive.component.map.base_map import BaseMap
from metadrive.component.map.pg_map import MapGenerateMethod
from metadrive.engine.asset_loader import AssetLoader
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.envs.scenario_env import ScenarioEnv

GATE_ENV_CONFIG = dict(
    progress_reward=1.0,  # per metre of progress along the logged route
    speed_reward=0.1,  # * min(speed / target_speed, 1)
    target_speed_kmh=40.0,
    lane_dev_penalty=0.5,  # * |lateral offset| / max_lateral_dist
    success_reward=5.0,
    terminal_penalty=0.0,  # reward on crash / out-of-road; 0 so the cost is not double counted
)


def deep_update(base, new):
    """Recursively merge nested dictionaries without mutating inputs."""
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    """Load a YAML config with recursive `base:` inheritance."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("base", None)
    if base:
        cfg = deep_update(load_config(Path(path).parent / base), cfg)
    return cfg


class GateScenarioEnv(ScenarioEnv):

    @classmethod
    def default_config(cls):
        config = super(GateScenarioEnv, cls).default_config()
        config.update(GATE_ENV_CONFIG, allow_add_new_key=True)
        config.update(
            dict(
                crash_vehicle_done=True,
                crash_object_done=True,
                crash_human_done=True,
                horizon=300,
                log_level=50,
            )
        )
        return config

    def reward_function(self, vehicle_id: str):
        cfg = self.config
        vehicle = self.agents[vehicle_id]
        nav = vehicle.navigation

        progress = nav.current_longitude - nav.last_longitude
        speed = min(vehicle.speed_km_h / cfg["target_speed_kmh"], 1.0)
        lane_dev = min(abs(nav.current_lateral) / cfg["max_lateral_dist"], 1.0)
        reward = cfg["progress_reward"] * progress + cfg["speed_reward"] * speed - cfg["lane_dev_penalty"] * lane_dev

        crashed = vehicle.crash_vehicle or vehicle.crash_object or vehicle.crash_human
        if self._is_arrive_destination(vehicle):
            reward = cfg["success_reward"]
        elif crashed or self._is_out_of_road(vehicle):
            reward = -cfg["terminal_penalty"]

        step_info = dict(
            route_completion=nav.route_completion,
            lateral_dist=nav.current_lateral,
            r_progress=progress,
            r_lane_dev=lane_dev,
            scenario_index=self.engine.current_seed,
        )
        return float(reward), step_info


class GateHighwayEnv(MetaDriveEnv):
    """Procedural curved highway loop (`BIG_BLOCK_SEQUENCE-CC`) with decoupled CMDP reward/cost."""

    @classmethod
    def default_config(cls):
        config = super(GateHighwayEnv, cls).default_config()
        config.update(
            dict(
                map_config={
                    BaseMap.GENERATE_TYPE: MapGenerateMethod.BIG_BLOCK_SEQUENCE,
                    BaseMap.GENERATE_CONFIG: "CC",
                    BaseMap.LANE_NUM: 3,
                },
                traffic_density=0.1,
                start_seed=0,
                num_scenarios=1000,
                horizon=800,
                log_level=50,
                use_lateral_reward=True,
                driving_reward=1.0,
                speed_reward=0.1,
                success_reward=5.0,
                # Route safety violations purely through info["cost"] (same CMDP contract as ScenarioEnv).
                out_of_road_penalty=0.0,
                crash_vehicle_penalty=0.0,
                crash_object_penalty=0.0,
                crash_sidewalk_penalty=0.0,
                vehicle_config=dict(
                    lidar=dict(num_lasers=120, distance=50, num_others=0),
                    side_detector=dict(num_lasers=12, distance=50),
                ),
            )
        )
        return config


def dataset_size(data_dir) -> int:
    if str(data_dir) == "highway":
        return 1000
    with open(Path(data_dir) / "dataset_summary.pkl", "rb") as f:
        return len(pickle.load(f))


def resolve_data_dir(data_dir):
    """`waymo` / `nuscenes` select bundled MetaDrive sets; `highway` selects procedural highway loop."""
    if data_dir in ("waymo", "nuscenes"):
        return AssetLoader.file_path(data_dir, unix_style=False)
    if data_dir == "highway":
        return "highway"
    return str(Path(data_dir).expanduser())


class GateEnv(gym.Wrapper):
    """Scenario sampling, optional frame stacking, and per-episode safety metrics in `info["ep_metrics"]`.

    MetaDrive allows one simulator per process, so train and eval splits are switched with
    `set_scenarios` instead of creating a second env.
    """

    def __init__(self, data_dir, scenarios=None, seed=0, sequential=False, env_config=None):
        self.data_dir = str(data_dir)
        raw_cfg = copy.deepcopy(env_config or {})
        self.frame_stack = max(1, int(raw_cfg.pop("frame_stack", 1)))

        if self.data_dir == "highway":
            base_cfg = GateHighwayEnv.default_config().to_dict() if hasattr(GateHighwayEnv.default_config(), "to_dict") else dict(GateHighwayEnv.default_config())
            # Ensure highway scenario pool covers all requested scenario indices cleanly.
            max_idx = max(scenarios) + 1 if scenarios is not None and len(scenarios) else 1000
            n_total = max(1000, max_idx)
            config = deep_update(dict(num_scenarios=n_total), raw_cfg)
            env = GateHighwayEnv(deep_update(dict(vehicle_config=base_cfg["vehicle_config"]), config))
        else:
            resolved = resolve_data_dir(data_dir)
            n_total = dataset_size(resolved)
            config = dict(data_directory=resolved, start_scenario_index=0, num_scenarios=n_total)
            base_vc = GateScenarioEnv.default_config()["vehicle_config"]
            if "vehicle_config" in raw_cfg:
                raw_cfg["vehicle_config"] = deep_update(dict(base_vc), raw_cfg["vehicle_config"])
            env = GateScenarioEnv(deep_update(config, raw_cfg))

        super().__init__(env)
        self.raw_obs_dim = int(self.env.observation_space.shape[0])
        if self.frame_stack > 1:
            low = np.tile(self.env.observation_space.low, self.frame_stack)
            high = np.tile(self.env.observation_space.high, self.frame_stack)
            self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        self._frames = deque(maxlen=self.frame_stack)
        self.rng = np.random.default_rng(seed)
        self.set_scenarios(range(n_total) if scenarios is None else scenarios, sequential)

    def set_scenarios(self, scenarios, sequential=False, probs=None):
        self.scenarios = np.asarray(list(scenarios), dtype=int)
        if self.data_dir == "highway" and len(self.scenarios):
            need = int(self.scenarios.max()) + 1
            if need > self.env.num_scenarios:
                self.env.num_scenarios = need
                self.env.config["num_scenarios"] = need
        self.sequential = sequential
        self.probs = probs
        self._next = 0

    @property
    def agent(self):
        return self.env.agent

    def _stack(self, obs, reset=False):
        obs = np.asarray(obs, dtype=np.float32)
        if self.frame_stack == 1:
            return obs
        if reset:
            self._frames.clear()
            for _ in range(self.frame_stack):
                self._frames.append(obs)
        else:
            self._frames.append(obs)
        return np.concatenate(list(self._frames), axis=-1)

    def reset(self, *, seed=None, options=None):
        if seed is None:
            if self.sequential:
                seed = int(self.scenarios[self._next % len(self.scenarios)])
                self._next += 1
            else:
                seed = int(self.rng.choice(self.scenarios, p=self.probs))
        obs, info = self.env.reset(seed=seed)
        self._pos = np.array(self.agent.position)
        self._ep = dict(scenario=seed, ret=0.0, cost=0.0, metres=0.0, steps=0, speed_sum=0.0)
        return self._stack(obs, reset=True), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        pos = np.array(self.agent.position)
        ep = self._ep
        ep["metres"] += float(np.linalg.norm(pos - self._pos))
        self._pos = pos
        ep["ret"] += reward
        ep["cost"] += info.get("cost", 0.0)
        ep["steps"] += 1
        ep["speed_sum"] += self.agent.speed_km_h
        if terminated or truncated:
            km = max(ep["metres"] / 1000.0, 1e-6)
            info["ep_metrics"] = dict(
                scenario=ep["scenario"],
                ret=ep["ret"],
                cost=ep["cost"],
                km=km,
                steps=ep["steps"],
                avg_speed_kmh=ep["speed_sum"] / ep["steps"],
                success=float(info.get("arrive_dest", False)),
                crash=float(info.get("crash", False)),
                out_of_road=float(info.get("out_of_road", False)),
                route_completion=float(info.get("route_completion", 0.0)),
                timeout=float(truncated and not terminated),
            )
        return self._stack(obs, reset=False), reward, terminated, truncated, info
