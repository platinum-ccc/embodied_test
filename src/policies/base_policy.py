from abc import ABC, abstractmethod
from typing import Any
class PolicyModel(ABC):
    @abstractmethod
    def predict_action(self, observation: Any) -> Any: ...
