from .base_trainer import Trainer
class LiberoTrainer(Trainer):
    def fit(self, **kwargs):
        raise NotImplementedError("Use train.py for the official LIBERO baseline in phase 1.")
