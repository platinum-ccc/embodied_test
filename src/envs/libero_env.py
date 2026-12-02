from typing import Any
from .base_env import EnvWrapper
class LiberoEnv(EnvWrapper):
    """Thin adapter; lazy import keeps configuration utilities dependency-light."""
    def __init__(self, **env_args: Any):
        from libero.libero.envs import OffScreenRenderEnv
        self.env = OffScreenRenderEnv(**env_args)
    def reset(self, **kwargs: Any) -> Any: return self.env.reset(**kwargs)
    def step(self, action: Any) -> tuple[Any, float, bool, dict]: return self.env.step(action)
    def render(self) -> Any: return self.env.render()
    def close(self) -> None: self.env.close()
