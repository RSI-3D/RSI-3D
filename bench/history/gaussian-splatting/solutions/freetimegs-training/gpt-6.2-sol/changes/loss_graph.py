# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Capture the frozen loss together with its weighted image gradient."""

import torch


class _TargetGraph:
    def __init__(self, compute_features, target, stream):
        self.target = torch.empty_like(target, memory_format=torch.preserve_format)
        self.target.copy_(target)
        for _ in range(3):
            compute_features(self.target)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
            self.features = compute_features(self.target)

    def replay(self, target):
        self.target.copy_(target)
        self.graph.replay()
        return self.features


class _LossGraph:
    def __init__(self, loss, prediction, features, weight, stream):
        self.prediction = torch.empty_like(prediction, memory_format=torch.preserve_format)
        self.prediction.copy_(prediction)
        self.prediction.requires_grad_(True)
        self.weight = self.prediction.new_tensor(weight)
        self.weight_value = weight

        def gradient():
            value = self.weight * loss(self.prediction, features)
            (adjoint,) = torch.autograd.grad(value, self.prediction)
            return value.detach(), adjoint

        with torch.enable_grad():
            for _ in range(3):
                gradient()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
                self.loss, self.gradient = gradient()

    def replay(self, prediction, weight):
        self.prediction.copy_(prediction)
        if self.weight_value != weight:
            self.weight.fill_(weight)
            self.weight_value = weight
        self.graph.replay()
        return self.loss, self.gradient


class _ImageGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prediction, value, gradient):
        ctx.save_for_backward(gradient)
        return value

    @staticmethod
    def backward(ctx, upstream):
        (gradient,) = ctx.saved_tensors
        return upstream * gradient, None, None


class GraphedLoss:
    def __init__(self, loss):
        self.loss = loss
        self.stream = torch.cuda.Stream()
        self.graphs = {}
        self.targets = {}

    @torch.no_grad()
    def prepare(self, target):
        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream(target.device))
        target.record_stream(stream)
        with torch.cuda.stream(stream):
            key = (target.shape, target.stride(), target.dtype)
            graph = self.targets.get(key)
            if graph is None:
                graph = _TargetGraph(self.loss.target_features, target, stream)
                self.targets[key] = graph
            return graph.replay(target)

    @torch.no_grad()
    def begin(self, prediction, features, weight):
        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream(prediction.device))
        prediction.record_stream(stream)
        with torch.cuda.stream(stream):
            key = (prediction.shape, prediction.stride(), prediction.dtype, id(features))
            graph = self.graphs.get(key)
            if graph is None:
                graph = _LossGraph(self.loss.score, prediction, features, weight, stream)
                self.graphs[key] = graph
            value, gradient = graph.replay(prediction, weight)
            return value, gradient, stream.record_event()

    @staticmethod
    def finish(prediction, result):
        value, gradient, ready = result
        torch.cuda.current_stream(prediction.device).wait_event(ready)
        return _ImageGradient.apply(prediction, value, gradient)
