"""Count only completed backward passes, and publish cumulative estimates."""

# Hooks run inside user training. Any observer error must disable metering
# without suppressing an exception from the model or stopping its backward pass.
# ruff: noqa: BLE001

import atexit
import json
import os
import sys
import time
from contextlib import nullcontext

import torch

from .counting import InputRule
from .distributed import replica_counts
from .probe import Unsupported, targets

MODALITIES = ("text", "vision", "action", "other")
LOG_PREFIX = os.getenv("TRAIN_OBS_LOG_PREFIX", "[ACCELERATING-METERING]:")


def diagnostic(status, **fields):
    message = json.dumps(dict(metering_status=status, **fields), separators=(",", ":"))
    try:
        print(LOG_PREFIX + message, flush=True)
    except (OSError, ValueError):
        # A closed log stream must not interrupt training.
        pass


class RuntimeHook:
    """Never serialize the metering engine, process group or closures with a model."""

    def __init__(self, callback):
        self.callback = callback

    def __call__(self, *args):
        self.callback(*args)

    def __reduce__(self):
        # A saved model may be restored with no observer installed. Module hooks
        # receive positional arguments and returning None leaves the result intact.
        return getattr, (nullcontext(), "__exit__")


class Meter:
    def __init__(self):
        self.pid = os.getpid()
        self.counts = None
        self.model_counts = {}
        self.rule = self.replicas = None
        self.failed = self.reported = False
        self.next_report = 0
        self.hook = None
        self.probes = 0
        self.discovery = torch.nn.modules.module.register_module_forward_pre_hook(self.discover)

    def reject(self, reason, status=None):
        if self.failed:
            return
        self.failed = True
        self.discovery.remove()
        if self.rule is not None:
            self.rule.end()
            self.rule.pending.clear()
        if self.hook is not None:
            self.hook.remove()
        if os.getenv("RANK", "0") == "0":
            status = status or ("incomplete" if self.counts is not None else "unsupported")
            diagnostic(status, reason=reason, **self.model_counts, final=False)

    def discover(self, model, args):
        if self.pid != os.getpid() or torch.utils.data.get_worker_info() is not None:
            self.discovery.remove()
            return
        if not model.training or not torch.is_grad_enabled():
            return
        self.probes += 1
        try:
            if self.probes > 64:
                self.reject("no trainable model found")
                return
            self.attach(model)
        except Exception as exc:
            self.reject(
                str(exc)
                if isinstance(exc, Unsupported)
                else "model discovery failed: " + type(exc).__name__
            )

    def attach(self, model):
        root = (
            model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        )
        params = list(root.parameters())
        if not any(p.requires_grad for p in params):
            return
        self.discovery.remove()
        self.replicas = replica_counts(model, params)
        self.rule = InputRule()
        self.model_counts = {
            "total_params": str(sum(p.numel() for p in params)),
            "trainable_params": str(sum(p.numel() for p in params if p.requires_grad)),
        }
        self.queue_callback = torch.autograd.Variable._execution_engine.queue_callback

        # Register cleanup before temporarily replacing torch operations.
        self.hook = model.register_forward_hook(
            RuntimeHook(self.forward), with_kwargs=True, always_call=True
        )
        self.rule.start(root)
        if os.getenv("TRAIN_OBS_METERING_PROFILE") == "1":
            atexit.register(
                lambda: print(
                    "PROFILE " + json.dumps(dict(rank=os.getenv("RANK"), **self.rule.stats)),
                    flush=True,
                )
            )
        atexit.register(self.publish, True)

    def forward(self, model, args, kwargs, output):
        probe = self.rule.end()
        if (
            self.failed
            or not model.training
            or not torch.is_grad_enabled()
            or self.pid != os.getpid()
        ):
            return
        try:
            outputs = targets(output)
            if not outputs:
                self.reject("no differentiable output")
                return
            t = time.perf_counter_ns()
            values = self.rule.measure(args, kwargs, probe, output)
            self.rule.stats["measure_ns"] += time.perf_counter_ns() - t
        except Exception as exc:
            self.reject(
                str(exc)
                if isinstance(exc, Unsupported)
                else "unsupported input layout " + type(exc).__name__
            )
            return

        queued = False

        def commit():
            nonlocal values
            if self.failed:
                return
            try:
                if self.counts is None:
                    self.counts = [0] * 5
                self.rule.pending.append(values)
                values = None
                self.rule.stats["commits"] += 1
                if len(self.rule.pending) >= 32:
                    self.rule.flush(self.counts)
                if time.monotonic() >= self.next_report:
                    self.publish()
            except Exception as exc:
                self.reject(
                    str(exc)
                    if isinstance(exc, Unsupported)
                    else "counter failed: " + type(exc).__name__,
                    "incomplete",
                )

        def backward(grad):
            nonlocal queued
            if grad is not None and not queued:
                queued = True
                try:
                    self.queue_callback(commit)
                except Exception:
                    self.reject("backward callback unavailable", "incomplete")

        try:
            for target in outputs:
                target.register_hook(backward)
        except Exception:
            self.reject("unable to observe model outputs")

    def publish(self, final=False):
        if self.failed or self.pid != os.getpid():
            return
        if final and (
            getattr(sys, "last_exc", None) is not None
            or getattr(sys, "last_type", None) is not None
        ):
            self.reject("uncaught exception at exit", "incomplete")
            return
        if self.counts is None:
            self.reject("no completed backward", "incomplete")
            return
        try:
            self.rule.flush(self.counts)
            counts = [int(n) for n in self.counts]
            # Flag invalid component totals before combining ranks.
            if any(n < 0 for n in counts[:4]):
                counts[4] = 1
            if self.replicas:
                signature = [list(self.rule.schema), self.model_counts]
                t = time.perf_counter_ns()
                counts = self.replicas.collect(counts, signature, final)
                self.rule.stats["exchange_ns"] += time.perf_counter_ns() - t
                if counts is None:
                    self.next_report = time.monotonic() + (60 if self.replicas.rank else 1)
                    return
            total = sum(counts[:4])
            if counts[4] or total <= 0:
                self.reject(
                    "mask projection and position count disagree",
                    "incomplete" if self.reported else "unsupported",
                )
                return
            values = {
                "total": str(total),
                "counting_method": "multimodal_sequence",
                "breakdown": dict(zip(MODALITIES, map(str, counts))),
            }
            diagnostic("estimated", **self.model_counts, **values, final=final)
            self.reported = True
            self.next_report = time.monotonic() + 60
        except Exception as exc:
            self.reject(
                str(exc) if isinstance(exc, Unsupported) else "counter exchange failed",
                "incomplete",
            )
