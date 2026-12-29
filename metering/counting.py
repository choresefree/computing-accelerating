"""Build one input plan, then batch the mask reductions after backward."""

import time

import torch

from .layouts import fusion, packed, prefix
from .probe import Probe, Unsupported, tensors


class Deferred:
    """Keep only small, versioned input buffers. Never hold a model output."""

    __slots__ = ("data", "versions")

    def __init__(self, data):
        self.data = data
        self.versions = tuple(t._version for t in data)

    def checked(self):
        if any(t._version != v for t, v in zip(self.data, self.versions)):
            raise Unsupported("input mutated before batched reduction")
        return self.data


class MaskBatch:
    """Cache slot indices after one graph observation. No per-step CUDA kernels on hits."""

    def __init__(self, fn, plan, xs):
        self.fn = fn
        self.signature = [(x.shape, x.dtype, x.device) for x in xs]
        self.variable = ()
        if fn is prefix:
            _, index, self.vision, self.action = plan
            self.indices = (index,)
        elif fn is fusion:
            (index, _, target, _), added = plan
            self.indices = (index,)
            self.batch = xs[index].shape[0]
            self.action = self.batch * target[0] * target[1]
            self.vision = self.batch * (added - 1)
            self.variable = tuple(
                i
                for i, x in enumerate(xs)
                if x.shape == xs[index].shape and x.ndim == 2 and not x.is_floating_point()
            )
        else:
            (seq, vectors, state, _, _), ids, gate, ratio = plan
            self.variable = seq
            self.batch = xs[ids].shape[0]
            masks = tuple(i for i in seq if i != ids)
            actions = (gate,) if gate is not None else tuple(i for i in vectors if i != state)
            self.num_masks = len(masks)
            self.indices = masks + actions
            patches = next(x for x in xs if x.ndim == 2 and x.is_floating_point())
            self.vision = patches.shape[0] // ratio if ratio else 0

    def capture(self, xs):
        # Fall back to the original full validation for new layouts, oversized
        # views, inference tensors and inputs with autograd history.
        if len(xs) != len(self.signature):
            return None
        sequence = xs[self.variable[0]].shape if self.variable else None
        if sequence is not None and (
            len(sequence) != 2
            or sequence[0] != self.batch
            or sequence[1] <= 3
            or self.batch * sequence[1] <= (self.action if self.fn is fusion else self.vision)
        ):
            return None
        for i, (x, (shape, dtype, device)) in enumerate(zip(xs, self.signature)):
            expected = sequence if i in self.variable else shape
            if x.shape != expected or x.dtype != dtype or x.device != device:
                return None
        data = tuple(xs[i] for i in self.indices)
        if any(
            x.requires_grad
            or x.is_inference()
            or x.untyped_storage().nbytes() > 262144
            or x.numel() > 262144
            for x in data
        ):
            return None
        return Deferred(data)

    def reduce(self, rows):
        cols = list(zip(*(r.checked() for r in rows)))
        count = len(rows)
        if self.fn is not packed:
            valid = torch.cat([x.flatten() for x in cols[0]]).sum(dtype=torch.int64)
            actions = self.action * count
            if self.fn is fusion:
                valid -= actions
            return (
                valid,
                self.vision * count,
                actions,
                self.batch * count if self.fn is fusion else 0,
                False,
            )
        ids = [torch.cat([x.flatten() for x in col]) for col in cols[: self.num_masks]]
        valid = torch.count_nonzero(ids[0] if len(ids) == 1 else ids[0] | ids[1])
        moves = [torch.cat(col).any(-1) for col in cols[self.num_masks :]]
        active = moves[0] if len(moves) == 1 else moves[0] | moves[1]
        actions = active.sum(dtype=torch.int64)
        if not self.vision:
            return 0, 0, actions, valid + self.batch * count, False
        return valid - self.vision * count, self.vision * count, actions, self.batch * count, False


class InputRule:
    schema = ("text", "vision", "continuous")

    def __init__(self):
        self.probe = self.plan = self.layout = None
        self.pending = []
        self.batch = None
        self.slots = None
        self.stats = {
            "deferred": 0,
            "measure_ns": 0,
            "probe_ns": 0,
            "flush_ns": 0,
            "exchange_ns": 0,
            "commits": 0,
            "batches": 0,
        }

    def start(self, root):
        self.probe = Probe(root)
        self.probe.__enter__()

    def end(self):
        probe, self.probe = self.probe, None
        if probe is not None:
            probe.__exit__(None, None, None)
            self.stats["probe_ns"] = probe.cpu
        return probe

    def measure(self, args, kwargs, p, result):
        # The common DDP case is a flat mapping of anonymous tensor slots.
        source = args[0] if not kwargs and len(args) == 1 else kwargs if not args else None
        if isinstance(source, dict) and all(map(torch.is_tensor, source.values())):
            # Preserve slot identity even for same-shaped tensors. Keys are
            # opaque to the rules and are never included in diagnostics.
            if p is not None:
                self.slots = tuple(source)
            if self.slots is None or tuple(source) == self.slots:
                xs = list(source.values())
            elif len(source) == len(self.slots) and all(k in source for k in self.slots):
                xs = [source[k] for k in self.slots]
            else:
                raise Unsupported("input slots changed")
        elif self.slots is not None:
            raise Unsupported("input mapping changed")
        else:
            xs = list(tensors((args, kwargs)))
        if p is not None:
            errors = []
            for fn in (prefix, fusion, packed):
                try:
                    self.plan, v = fn(xs, p)
                except Unsupported as e:
                    errors.append(str(e))
                    continue
                self.fn = fn
                self.batch = MaskBatch(fn, self.plan, xs)
                self.schema = (fn.__name__,)
                return (*v, False)
            if not torch.is_tensor(result):
                raise Unsupported(" | ".join(errors))
            try:
                self.plan, joint = p.infer(xs, result)
            except Unsupported as e:
                raise Unsupported(" | ".join(errors + [str(e)]))
            self.fn = None
            self.layout = tuple((tuple(x.shape), x.dtype) for x in xs)
        if self.fn:
            deferred = self.batch.capture(xs)
            if deferred is not None:
                return deferred
            _, v = self.fn(xs, self.plan)
            return (*v, False)
        i, views, k, slots = self.plan
        if (
            self.layout != tuple((tuple(x.shape), x.dtype) for x in xs)
            or xs[k].shape != result.shape
            or slots != xs[i].shape[1] + sum(n for j, n in views) + xs[k].shape[1]
        ):
            raise Unsupported("position count changed")
        # The caller can refill masks in place before the next batched reduction.
        # Only snapshot the Boolean masks, never the images or activations.
        return (
            xs[i].detach().clone(),
            tuple(xs[j].detach().clone() for j, _ in views),
            xs[k].shape[0] * xs[k].shape[1],
            joint.detach().clone() if p is not None else None,
        )

    def flush(self, out):
        if not self.pending:
            return
        t = time.perf_counter_ns()
        rows = self.pending
        self.pending = []
        if self.fn:
            deferred = [r for r in rows if isinstance(r, Deferred)]
            if deferred:
                rows = [r for r in rows if not isinstance(r, Deferred)]
                rows.append(self.batch.reduce(deferred))
                self.stats["deferred"] += len(deferred)
            for j, col in enumerate(zip(*rows)):
                if len(col) == 1:
                    out[j] += col[0]
                else:
                    out[j] += torch.stack(col).sum() if torch.is_tensor(col[0]) else sum(col)
        else:
            text = torch.cat([v[0] for v in rows]).sum()
            widths = [n for j, n in self.plan[1]]
            vis = sum(torch.cat([v[1][j] for v in rows]).sum() * n for j, n in enumerate(widths))
            seq = sum(v[2] for v in rows)
            if rows[0][-1] is not None:
                assert len(rows) == 1
                out[4] = text + vis + seq != rows[0][-1].sum()
            out[0] += text
            out[1] += vis
            out[3] += seq
        self.stats["batches"] += 1
        self.stats["flush_ns"] += time.perf_counter_ns() - t
