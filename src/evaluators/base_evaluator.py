from abc import ABC, abstractmethod
from typing import Any
class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, **kwargs: Any) -> dict[str, Any]: ...
