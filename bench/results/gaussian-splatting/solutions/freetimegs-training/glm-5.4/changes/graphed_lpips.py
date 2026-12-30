# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""CUDA-graph replay of the frozen LPIPS network.

The AlexNet LPIPS network runs ~85 tiny kernels per image (two images per
step, plus their backward), which makes the step launch-bound rather than
compute-bound. Replaying the exact same kernels from two captured graphs
keeps the arithmetic bit-identical while removing every per-kernel launch.
"""

import torch


class GraphedLpips(torch.autograd.Function):
    """Applies a captured LPIPS forward/backward pair to live inputs.

    Inputs are copied into the static capture buffers, the forward graph is
    replayed, and the backward graph replays the captured gradient kernels.
    """

    @staticmethod
    def forward(ctx, pred, gt, state):
        state.pred.copy_(pred)
        state.gt.copy_(gt)
        state.forward_graph.replay()
        ctx.state = state
        return state.output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        state = ctx.state
        state.grad_output.copy_(grad_output)
        state.backward_graph.replay()
        return state.grad_pred.clone(), None, None


class GraphedLpipsState:
    """Owns the static buffers and the two captured graphs."""

    def __init__(self, net, height, width, device):
        self.net = net
        # The static buffers must reproduce the exact strides of the live
        # inputs: cuDNN picks its convolution kernels from the input layout,
        # so a differently strided buffer would change the arithmetic in the
        # last bits. ``chw(renderer_output)`` is a contiguous NCHW tensor (the
        # renderer hands out a permuted CHW image) while ``chw(gt)`` is a
        # permuted view of a contiguous HWC frame.
        self.pred = torch.zeros((1, 3, height, width), device=device, requires_grad=True)
        self.gt = torch.zeros((1, height, width, 3), device=device).permute(0, 3, 1, 2)
        self.checked = False
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # Warm up every lazy allocation (cuDNN workspaces in particular)
            # outside of the capture: allocating during capture fails with
            # CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED.
            grad_output = torch.zeros((1, 1, 1, 1), device=device)
            for _ in range(3):
                output = net(2 * self.pred - 1, 2 * self.gt - 1)
                torch.autograd.grad(
                    output, self.pred, grad_outputs=grad_output, retain_graph=True
                )
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle()
        self.forward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward_graph, pool=pool):
            self.raw_output = net(2 * self.pred - 1, 2 * self.gt - 1)
            # Returning a tensor from an autograd.Function re-bases its
            # grad_fn, so hand out a clone and keep the captured edge intact.
            self.output = self.raw_output.clone()
        self.grad_output = torch.zeros_like(self.output)
        self.backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.backward_graph, pool=pool):
            self.grad_pred = torch.autograd.grad(
                self.raw_output, self.pred, grad_outputs=self.grad_output
            )[0]
        torch.cuda.synchronize()

    @torch.no_grad()
    def check(self, pred, gt):
        """Verify that the replayed graph is bit-exact on live inputs.

        Compares the captured forward against an eager evaluation on real
        training inputs. The caller falls back to the eager network if the
        input layouts ever stop matching the captured ones, instead of
        silently training on slightly different arithmetic.
        """
        self.pred.copy_(pred)
        self.gt.copy_(gt)
        self.forward_graph.replay()
        eager = self.net(2 * pred - 1, 2 * gt - 1)
        self.checked = True
        return bool(torch.equal(self.output, eager))


def graph_lpips(net, height, width, device):
    """Returns a callable computing LPIPS from captured graphs, or None."""
    try:
        return GraphedLpipsState(net, height, width, device)
    except Exception:  # noqa: BLE001 - graph capture is an optional fast path
        return None
