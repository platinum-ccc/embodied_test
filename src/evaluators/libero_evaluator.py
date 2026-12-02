from .base_evaluator import Evaluator
class LiberoEvaluator(Evaluator):
    def evaluate(self, **kwargs):
        raise NotImplementedError("Use eval.py for the official LIBERO evaluator in phase 1.")
