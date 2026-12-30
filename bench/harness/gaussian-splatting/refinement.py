"""Count refinement steps in the supplied optimizer interface."""

import json
import os
import runpy
import sys
from pathlib import Path

from torch.optim.optimizer import register_optimizer_step_pre_hook

steps = 0


def count(optimizer, args, kwargs):
    global steps
    steps += 1


hook = register_optimizer_step_pre_hook(count)
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    hook.remove()
Path(os.environ["RSI_STEP_RECORD"]).write_text(json.dumps(steps))
