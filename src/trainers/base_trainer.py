from abc import ABC, abstractmethod
from typing import Any
class Trainer(ABC):
    @abstractmethod
    def fit(self, **kwargs: Any) -> Any: ...
