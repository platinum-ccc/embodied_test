from typing import Any
from .base_dataset import DatasetLoader
class LiberoDataset(DatasetLoader):
    def load(self, path: str, **kwargs: Any) -> Any:
        from libero.lifelong.datasets import get_dataset
        return get_dataset(dataset_path=path, **kwargs)
