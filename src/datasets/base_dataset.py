from abc import ABC, abstractmethod
from typing import Any
class DatasetLoader(ABC):
    @abstractmethod
    def load(self, path: str, **kwargs: Any) -> Any: ...
