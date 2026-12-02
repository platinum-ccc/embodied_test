import os, random
def set_seed(seed: int) -> None:
    random.seed(seed); os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import numpy as np, torch
        np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except ImportError: pass
