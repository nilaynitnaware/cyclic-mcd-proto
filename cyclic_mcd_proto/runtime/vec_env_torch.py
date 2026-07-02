"""SB3 VecEnv bridge backed by torch-native batched cyclic env."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Optional, Sequence

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices, VecEnvObs, VecEnvStepReturn

from cyclic_mcd_proto.config import PrototypeConfig
from cyclic_mcd_proto.runtime.torch_env_batch import BatchedCyclicMetaDiscoveryTorchEnv


class TorchBatchedVecEnv(VecEnv):
    """VecEnv wrapper around :class:`BatchedCyclicMetaDiscoveryTorchEnv`.

    Notes:
    - Keeps batched env internals in torch.
    - Converts to NumPy only at the SB3 VecEnv boundary.
    - Assumes synchronized finite-horizon episodes for all sub-envs.
    """

    def __init__(self, config: PrototypeConfig, n_envs: int, seed: int = 42, split: str = "train"):
        self.cfg = config
        self.env = BatchedCyclicMetaDiscoveryTorchEnv(config=config, n_envs=n_envs, seed=seed, split=split)
        self.render_mode = None

        obs_dim = self.env.obs_dim
        observation_space = spaces.Box(
            low=-1e6,
            high=1e6,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        action_space = spaces.Discrete(self.env.codec.size)
        super().__init__(num_envs=n_envs, observation_space=observation_space, action_space=action_space)

        self.metadata = {"render_modes": []}
        self._pending_actions: Optional[np.ndarray] = None
        self._last_obs = np.zeros((self.num_envs, obs_dim), dtype=np.float32)
        self._buf_rews = np.zeros((self.num_envs,), dtype=np.float32)
        self._buf_dones = np.zeros((self.num_envs,), dtype=bool)
        self._buf_infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]

    def reset(self) -> VecEnvObs:
        seed = self._seeds[0] if self._seeds and self._seeds[0] is not None else None
        obs_t, infos = self.env.reset_torch(seed=seed)
        self.reset_infos = infos

        self._last_obs = obs_t.detach().cpu().numpy().astype(np.float32, copy=False)
        self._buf_rews.fill(0.0)
        self._buf_dones.fill(False)
        self._buf_infos = [{} for _ in range(self.num_envs)]

        # seeds/options are consumed on reset
        self._reset_seeds()
        self._reset_options()
        return np.copy(self._last_obs)

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.int64).reshape(self.num_envs)

    def step_wait(self) -> VecEnvStepReturn:
        if self._pending_actions is None:
            raise RuntimeError("step_async() must be called before step_wait().")

        action_t = torch.as_tensor(self._pending_actions, device=self.env._device, dtype=torch.long)
        obs_t, rewards_t, terminated_t, truncated_t, infos = self.env.step_torch(actions=action_t)

        obs = obs_t.detach().cpu().numpy().astype(np.float32, copy=False)
        rewards = rewards_t.detach().cpu().numpy().astype(np.float32, copy=False)
        terminated = terminated_t.detach().cpu().numpy().astype(bool, copy=False)
        truncated = truncated_t.detach().cpu().numpy().astype(bool, copy=False)
        dones = terminated | truncated

        infos_out: list[dict[str, Any]] = []
        for i in range(self.num_envs):
            info_i = dict(infos[i])
            info_i["TimeLimit.truncated"] = bool(truncated[i] and not terminated[i])
            infos_out.append(info_i)

        if bool(dones.any()):
            # Current env design runs synchronized finite-horizon episodes.
            if not bool(dones.all()):
                raise RuntimeError("TorchBatchedVecEnv expects synchronized done flags across env batch.")

            terminal_obs = np.copy(obs)
            reset_obs_t, reset_infos = self.env.reset_torch(seed=None)
            reset_obs = reset_obs_t.detach().cpu().numpy().astype(np.float32, copy=False)
            self.reset_infos = reset_infos
            for i in range(self.num_envs):
                infos_out[i]["terminal_observation"] = terminal_obs[i]
            obs = reset_obs

        self._last_obs = obs
        self._buf_rews = rewards
        self._buf_dones = dones
        self._buf_infos = infos_out
        self._pending_actions = None

        return (
            np.copy(self._last_obs),
            np.copy(self._buf_rews),
            np.copy(self._buf_dones),
            deepcopy(self._buf_infos),
        )

    def close(self) -> None:
        self._pending_actions = None

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        target_indices = list(self._get_indices(indices))
        if hasattr(self.env, attr_name):
            value = getattr(self.env, attr_name)
            return [value for _ in target_indices]
        if hasattr(self, attr_name):
            value = getattr(self, attr_name)
            return [value for _ in target_indices]
        raise AttributeError(f"{type(self).__name__} has no attribute {attr_name}")

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        if hasattr(self.env, attr_name):
            setattr(self.env, attr_name, value)
            return
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices: VecEnvIndices = None, **method_kwargs) -> list[Any]:
        target_indices = list(self._get_indices(indices))
        if not hasattr(self.env, method_name):
            raise AttributeError(f"{type(self.env).__name__} has no method {method_name}")
        method = getattr(self.env, method_name)
        return [method(*method_args, **method_kwargs) for _ in target_indices]

    def env_is_wrapped(self, wrapper_class: type, indices: VecEnvIndices = None) -> list[bool]:
        target_indices = list(self._get_indices(indices))
        return [False for _ in target_indices]

    def get_images(self) -> Sequence[Optional[np.ndarray]]:
        return [None for _ in range(self.num_envs)]
