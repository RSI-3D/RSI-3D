"""Override the upstream hard-coded zero while retaining its safe_state setup."""
import os
import random
import runpy
import sys
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from utils import general_utils
original=general_utils.safe_state
seed=int(sys.argv[1])
def set_seed(silent):
    original(silent)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
general_utils.safe_state=set_seed
sys.argv=sys.argv[2:]
print(f"Assigned training seed {seed}",flush=True)
runpy.run_path(sys.argv[0],run_name="__main__")
