"""Infer multimodal token layouts and validate their reuse on later steps."""

import torch

from .probe import Unsupported, only


def prefix(xs, p):
    # Restrict the reusable plan to fixed layouts without extra per-view or per-step masks.
    layout = tuple((tuple(x.shape), x.dtype, x.device) for x in xs)
    if isinstance(p, tuple):
        signature, index, vision, action = p
        if layout != signature:
            raise Unsupported("prefix input layout changed")
        return p, (xs[index].sum(dtype=torch.int64), vision, action, 0)

    index = only(
        [i for i, x in enumerate(xs) if x.dtype == torch.bool and x.ndim == 2],
        "expected one prompt mask",
    )
    mask = xs[index]
    batch = mask.shape[0]
    only(
        [x for x in xs if x.dtype in (torch.int32, torch.int64) and x.shape == mask.shape],
        "expected aligned discrete inputs",
    )
    only([x for x in xs if x.is_floating_point() and x.ndim == 2], "expected one state vector")
    target = only(
        [x for x in xs if x.is_floating_point() and x.ndim == 3], "expected one continuous sequence"
    )
    views = sum(x.ndim == 4 and x.is_floating_point() for x in xs)
    if not views or len(xs) != views + 4 or any(x.shape[0] != batch or x.numel() == 0 for x in xs):
        raise Unsupported("unsupported or masked view layout")

    # Find aligned embeddings and mask chunks, then require a join of the two mask outputs.
    masks = [
        (ptr, shape, chunks)
        for ptr, shape, dtype, chunks in p.cats
        if len(shape) == 2 and dtype == torch.bool and shape[0] == batch
    ]
    embeddings = [
        tuple(part[1][:2] for part in chunks)
        for _, shape, dtype, chunks in p.cats
        if len(shape) == 3 and dtype.is_floating_point and shape[0] == batch
    ]
    src = (mask.data_ptr(), tuple(mask.shape), tuple(mask.stride()))
    pre, dims, parts = only(
        [
            row
            for row in masks
            if len(row[2]) == views + 2
            and row[2][-2] == src
            and row[2][-1][1] == (batch, 1)
            and all(stride[-1] == 0 and shape[1] > 1 for _, shape, stride in row[2][:-2])
            and tuple(part[1] for part in row[2]) in embeddings
        ],
        "ambiguous or missing multimodal prefix",
    )
    tail = tuple(target.shape[:2])
    if (tail,) not in embeddings:
        raise Unsupported("missing continuous embeddings")
    post = only(
        [ptr for ptr, shape, chunks in masks if shape == tail and len(chunks) == 1],
        "ambiguous or missing continuous suffix",
    )
    only(
        [
            ptr
            for ptr, _, chunks in masks
            if [(x, s) for x, s, _ in chunks] == [(pre, dims), (post, tail)]
        ],
        "prefix and suffix not joined",
    )
    vision = batch * sum(shape[1] for _, shape, _ in parts[:-2])
    action = batch * tail[1]
    return (layout, index, vision, action), (mask.sum(dtype=torch.int64), vision, action, 0)


def fusion(xs, p):
    """Estimate a scalar-coded target sequence with a visual and single-vector insert."""
    i = only(
        [k for k, x in enumerate(xs) if x.ndim == 2 and x.dtype == torch.bool],
        "ambiguous sequence mask",
    )
    mask = xs[i]
    b, n = mask.shape
    discrete = [x for x in xs if x.dtype in (torch.int32, torch.int64) and x.shape == mask.shape]
    if len(discrete) != 2 or len(xs) != 6 or any(x.shape[0] != b for x in xs if x.ndim):
        raise Unsupported("unrecognized fusion inputs")
    vector, target, image = [
        only([x for x in xs if x.ndim == d and x.is_floating_point()], "ambiguous fusion input")
        for d in (2, 3, 4)
    ]
    if not b or target.numel() >= b * n:
        raise Unsupported("target does not fit sequence")
    layout = (i, tuple(vector.shape[1:]), tuple(target.shape[1:]), tuple(image.shape[1:]))
    if isinstance(p, tuple):
        expected, added = p
        if expected != layout:
            raise Unsupported("fusion input layout changed")
    else:
        # Trace the two original slices by address, including non-contiguous masks.
        added = only(
            [
                parts[1][1][1]
                for _, shape, dtype, parts in p.cats
                if dtype == torch.bool
                and len(shape) == 2
                and len(parts) == 3
                and parts[0] == (mask.data_ptr(), (b, 1), tuple(mask.stride()))
                and parts[2]
                == (
                    mask.data_ptr() + mask.stride(1) * mask.element_size(),
                    (b, n - 1),
                    tuple(mask.stride()),
                )
            ],
            "no unique sequence mask insertion",
        )
        # Match the insertion in embedding space and trace the inserted tensor's producer.
        middle = only(
            [
                parts[1][:2]
                for _, shape, dtype, parts in p.cats
                if len(shape) == 3
                and dtype.is_floating_point
                and shape[:2] == (b, n + added)
                and [s[1] for _, s, _ in parts] == [1, added, n - 1]
            ],
            "no unique embedding insertion",
        )
        only(
            [
                parts
                for ptr, shape, _, parts in p.cats
                if (ptr, shape) == middle
                and added > 2
                and [s[1] for _, s, _ in parts] == [added - 1, 1]
            ],
            "ambiguous visual and vector split",
        )
        p = (layout, added)
    actions = target.numel()
    return p, (mask.sum(dtype=torch.int64) - actions, b * (added - 1), actions, b)


def packed(xs, p):
    """Estimate positions in a packed sequence with a padded continuous target."""
    ints = (torch.int32, torch.int64)
    seq = [
        i
        for i, x in enumerate(xs)
        if x.ndim == 2 and x.shape[1] > 3 and x.dtype in (*ints, torch.bool)
    ]
    patches = only(
        [x for x in xs if x.ndim == 2 and x.is_floating_point()], "ambiguous patch matrix"
    )
    only(
        [x for x in xs if x.ndim == 2 and x.shape[1] == 3 and x.dtype in ints],
        "ambiguous patch grid",
    )
    vectors = [i for i, x in enumerate(xs) if x.ndim == 3 and x.is_floating_point()]
    targets = [i for i in vectors if xs[i].shape[1] > 1]
    state = only([i for i in vectors if xs[i].shape[1] == 1], "ambiguous state position")
    if len(seq) not in (2, 3) or len(targets) != 2 or xs[targets[0]].shape != xs[targets[1]].shape:
        raise Unsupported("missing packed masks")
    b, n = xs[seq[0]].shape
    if (
        not b
        or any(xs[i].shape != (b, n) for i in seq)
        or any(xs[i].shape[0] != b for i in vectors)
    ):
        raise Unsupported("inconsistent packed batch")
    layout = (tuple(seq), tuple(vectors), state, tuple(xs[targets[0]].shape[1:]), patches.shape[1])
    if isinstance(p, tuple):
        expected, ids, gate, ratio = p
        if expected != layout:
            raise Unsupported("packed layout changed")
    else:
        ids = only(
            [i for i in seq if (xs[i].data_ptr(), (b, n)) in p.embeddings],
            "untraced packed embedding",
        )
        # A per-row mask is stronger evidence than an unrelated loss reduction.
        reduced = [i for i in targets if (xs[i].data_ptr(), tuple(xs[i].shape)) in p.row_masks]
        if len(reduced) > 1:
            raise Unsupported("ambiguous packed row mask")
        if not reduced:
            reduced = [i for i in targets if (xs[i].data_ptr(), tuple(xs[i].shape)) in p.sums]
        gate = reduced[0] if len(reduced) == 1 else None
        inserts = [
            s[0]
            for dst, s in p.scatters
            if len(dst) == 3 and dst[:2] == (b, n) and len(s) == 2 and s[1] == dst[2] and s[0] > 0
        ]
        ratio = 0
        if len(inserts) == 1 and patches.shape[0] % inserts[0] == 0:
            ratio = patches.shape[0] // inserts[0]
        p = (layout, ids, gate, ratio)
    # A second aligned indicator can mark a subset of the valid positions.
    masks = [xs[i] for i in seq if i != ids]
    valid = torch.count_nonzero(masks[0] if len(masks) == 1 else masks[0] | masks[1])
    if gate is not None:
        actions = xs[gate].any(-1).sum(dtype=torch.int64)
    else:
        # A dtype cast can break alias tracking. Both tensors must be zero on padded rows.
        actions = (xs[targets[0]].any(-1) | xs[targets[1]].any(-1)).sum(dtype=torch.int64)
    if not ratio:
        return p, (0, 0, actions, valid + b)
    if patches.shape[0] % ratio or patches.shape[0] // ratio > b * n:
        raise Unsupported("packed insertion changed")
    vision = patches.shape[0] // ratio
    return p, (valid - vision, vision, actions, b)
