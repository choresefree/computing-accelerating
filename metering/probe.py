"""Observe tensor operations during the first eager forward pass."""

import time
from collections.abc import Mapping
from dataclasses import fields, is_dataclass

import torch


class Unsupported(ValueError):
    pass


def tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (list, tuple, Mapping)):
        for item in value.values() if isinstance(value, Mapping) else value:
            yield from tensors(item)
    elif is_dataclass(value) and not isinstance(value, type):
        for f in fields(value):
            yield from tensors(getattr(value, f.name))
    elif hasattr(value, "__dict__") and not isinstance(value, torch.nn.Module):
        yield from tensors(vars(value))


def targets(output):
    return [x for x in tensors(output) if x.requires_grad]


def only(seq, reason):
    if len(seq) != 1:
        raise Unsupported(reason)
    return next(iter(seq))


class Probe:
    def __init__(self, root):
        self.tree, self.masks, self.full = {}, [], {}
        self.bad = False
        self.root = root
        self.cats = []
        self.embeddings = []
        self.scatters = []
        self.sums = []
        self.row_masks = []
        self.undo = []
        self.handles = []
        self.cpu = 0

    def __enter__(self):
        def see(m, x):
            if x and torch.is_tensor(x[0]):
                self.embeddings.append((x[0].data_ptr(), tuple(x[0].shape)))

        for m in self.root.modules():
            if isinstance(m, torch.nn.Embedding):
                self.handles.append(m.register_forward_pre_hook(see))

        def wrap(mod, name):
            fn = getattr(mod, name)

            def call(*a, **kw):
                y = fn(*a, **kw)
                t = time.perf_counter_ns()
                try:
                    dim = a[1] if len(a) > 1 else kw.get("dim", 0)
                    x = a[0] if a else kw.get("input")
                    if name == "cat" and y.ndim in (2, 3) and dim in (1, 1 - y.ndim):
                        parts = x if x is not None else kw["tensors"]
                        self.cats.append(
                            (
                                y.data_ptr(),
                                tuple(y.shape),
                                y.dtype,
                                [(v.data_ptr(), tuple(v.shape), tuple(v.stride())) for v in parts],
                            )
                        )
                        if y.ndim == 2 and y.dtype == torch.bool:
                            self.tree[y._cdata] = (y, tuple(parts))
                    elif name == "ones" and y.ndim == 2 and y.dtype == torch.bool:
                        self.full[(y.data_ptr(), tuple(y.shape), tuple(y.stride()))] = y
                    elif name == "cumsum" and x.dtype == torch.bool and x._cdata in self.tree:
                        if not self.masks or self.masks[-1] is not x:
                            self.masks.append(x)
                    elif name == "masked_scatter":
                        src = a[2] if len(a) > 2 else kw["source"]
                        self.scatters.append((tuple(x.shape), tuple(src.shape)))
                    elif (
                        x is not None
                        and name in ("sum", "any")
                        and x.ndim == 3
                        and (name == "sum" or dim in (-1, 2))
                    ):
                        reductions = self.row_masks if name == "any" else self.sums
                        reductions.append((x.data_ptr(), tuple(x.shape)))
                except Exception:  # noqa: BLE001 - Only tracing failed. Return the original result.
                    self.bad = True
                self.cpu += time.perf_counter_ns() - t
                return y

            self.undo.append((mod, name, fn))
            setattr(mod, name, call)

        for name in ("cat", "ones", "cumsum", "sum", "any"):
            wrap(torch, name)
        for name in ("cumsum", "masked_scatter", "sum", "any"):
            wrap(torch.Tensor, name)

    def __exit__(self, *a):
        for mod, name, fn in self.undo:
            setattr(mod, name, fn)
        for h in self.handles:
            h.remove()
        self.undo.clear()
        self.handles.clear()

    def leaves(self, x):
        if x._cdata in self.tree:
            for child in self.tree[x._cdata][1]:
                yield from self.leaves(child)
        else:
            yield x

    def infer(self, xs, result):
        if self.bad:
            raise Unsupported("incomplete mask graph")
        joint = only(self.masks, "expected one concatenated position mask")
        batch, slots = joint.shape
        text, views, continuous = [], [], []
        for leaf in self.leaves(joint):
            n = leaf.shape[1]
            if (leaf.data_ptr(), tuple(leaf.shape), tuple(leaf.stride())) in self.full:
                # An unpadded tail can only be attributed to a continuous target
                # when the model returns an unreduced loss with the same layout.
                continuous.append(
                    only(
                        [
                            i
                            for i, v in enumerate(xs)
                            if v.is_floating_point()
                            and v.ndim == 3
                            and v.shape[:2] == leaf.shape
                            and v.shape == result.shape
                        ],
                        "ambiguous continuous target",
                    )
                )
                continue
            i = only(
                [
                    i
                    for i, v in enumerate(xs)
                    if v.dtype == torch.bool and v.data_ptr() == leaf.data_ptr()
                ],
                "mask not traceable to an input",
            )
            src = xs[i]
            if src.ndim == 1 and src.shape[0] == batch and leaf.stride(-1) == 0:
                views.append((i, n))
            elif src.ndim == 2 and src.shape == leaf.shape and src.stride() == leaf.stride():
                only(
                    [
                        v
                        for v in xs
                        if v.dtype in (torch.int32, torch.int64) and v.shape == leaf.shape
                    ],
                    "missing or ambiguous discrete sequence",
                )
                text.append(i)
            else:
                raise Unsupported("unidentified mask projection")
        if not views or len(views) != len([x for x in xs if x.is_floating_point() and x.ndim == 4]):
            raise Unsupported("ambiguous image slots")
        if len({i for i, _ in views}) != len(views):
            raise Unsupported("shared image gate")
        return (
            only(text, "ambiguous discrete masks"),
            tuple(views),
            only(continuous, "ambiguous target sequence"),
            slots,
        ), joint
