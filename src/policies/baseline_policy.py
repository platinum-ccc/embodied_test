from typing import Any
from .base_policy import PolicyModel
class OfficialLiberoPolicy(PolicyModel):
    def __init__(self, policy: Any): self.policy = policy
    def predict_action(self, observation: Any) -> Any: return self.policy.get_action(observation)
