# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Sparse CUDA-event samples on the training stream; synchronize once after timing."""

import json
import threading
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch


class PhaseSamples:
    def __init__(self):
        self.rows = []
        self.current = None

    def begin(self, step):
        # Six contiguous 128-step windows include ordinary, SH flush and relocation steps.
        if 256 <= step % 5000 < 384:
            self.current = (step, [])
            self.rows.append(self.current)
            self.mark("start")
        else:
            self.current = None

    def mark(self, name):
        if self.current is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.current[1].append((name, event, perf_counter_ns()))

    def snapshot(self, path):
        finished = list(self.rows[-128:])
        if len(finished) == 128 and finished[-1][1][-1][1].query():
            threading.Thread(
                target=self.save, args=(path, finished), daemon=True
            ).start()

    def save(self, path, source=None):
        rows = []
        for step, events in self.rows if source is None else source:
            gpu, host = {}, {}
            for (prev, a, at), (name, b, bt) in zip(events, events[1:]):
                gpu[name] = a.elapsed_time(b)
                host[name] = (bt - at) / 1e6
            rows.append(dict(step=step, gpu_ms=gpu, host_ms=host))
        if not rows:
            return
        names = rows[0]["gpu_ms"]
        means = {
            name: float(np.mean([r["gpu_ms"][name] for r in rows])) for name in names
        }
        total = sum(means.values())
        summary = {
            name: dict(
                mean_ms=mean,
                percent=100 * mean / total,
                p50_ms=float(np.percentile([r["gpu_ms"][name] for r in rows], 50)),
                p95_ms=float(np.percentile([r["gpu_ms"][name] for r in rows], 95)),
            )
            for name, mean in means.items()
        }
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(
                    count=len(rows),
                    first_step=rows[0]["step"],
                    last_step=rows[-1]["step"],
                    mean_total_ms=total,
                    summary=summary,
                    rows=rows,
                ),
                indent=2,
            )
        )
        tmp.replace(path)
