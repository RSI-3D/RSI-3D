# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Stream a seeded sequence of admitted views through pinned host and device buffers."""

import queue
import threading
import torch

class PrefetchedViews:
    def __init__(self,rgb,plan,depth=4):
        self.host=rgb.as_subclass(torch.Tensor)
        shape=(1,)+tuple(self.host.shape[2:])
        self.pinned=[torch.empty(shape,dtype=self.host.dtype,pin_memory=True) for _ in range(depth)]
        self.device=[torch.empty(shape,dtype=self.host.dtype,device='cuda') for _ in range(depth)]
        self.copy_stream=torch.cuda.Stream()
        self.uploaded=[torch.cuda.Event() for _ in range(depth)]
        self.consumed=[torch.cuda.Event() for _ in range(depth)]
        self.free=queue.Queue()
        self.ready=queue.Queue()
        for i in range(depth):
            self.free.put((i,False))
        self.plan=plan
        self.worker=threading.Thread(target=self._copy,daemon=True)
        self.worker.start()

    def _copy(self):
        try:
            with torch.inference_mode(), torch.cuda.stream(self.copy_stream):
                for frame,cam in self.plan:
                    slot,used=self.free.get()
                    if used:
                        self.consumed[slot].synchronize()
                    self.pinned[slot].copy_(self.host[frame,cam:cam+1])
                    self.device[slot].copy_(self.pinned[slot],non_blocking=True)
                    self.uploaded[slot].record(self.copy_stream)
                    self.ready.put((frame,cam,slot))
        except BaseException as err:
            self.ready.put(err)

    def get(self):
        item=self.ready.get()
        if isinstance(item,BaseException):
            raise item
        frame,cam,self.active=item
        torch.cuda.current_stream().wait_event(self.uploaded[self.active])
        return frame,cam,self.device[self.active]

    def release(self):
        self.consumed[self.active].record(torch.cuda.current_stream())
        self.free.put((self.active,True))
