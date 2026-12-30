# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Launch the bundled module with a recorded, reproducible initialization seed."""

import os
import random
import runpy
import sys

import numpy as np
import torch

module, *arguments = sys.argv[1:]
seed = int(os.environ['FTGSPP_SEED'])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
sys.argv = [module, *arguments]
runpy.run_module(module, run_name='__main__', alter_sys=True)
