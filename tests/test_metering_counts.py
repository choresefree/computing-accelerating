"""CPU token counting tests adapted from computing-metering@3d2a904."""

import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is required for metering tests") from exc

from metering.counting import InputRule, MaskBatch
from metering.layouts import fusion, packed, prefix
from metering.probe import Probe, Unsupported
from metering.runtime import Meter


class MaskBatchTest(unittest.TestCase):
    def test_fixed_prefix_mixed_batch_and_mutation(self):
        mask = torch.tensor([[True, False]])
        inputs = [mask, torch.zeros_like(mask, dtype=torch.long)]
        plan = (tuple((x.shape, x.dtype, x.device) for x in inputs), 0, 8, 3)
        rule = InputRule()
        rule.fn, rule.plan = prefix, plan
        rule.batch = MaskBatch(prefix, plan, inputs)
        # A view can be small and still pin a large allocation, so count immediately.
        view = torch.ones(300000, dtype=torch.bool)[:2].reshape(1, 2)
        self.assertIsNone(rule.batch.capture([view, inputs[1]]))
        for v in [mask, view, mask]:
            rule.pending.append(rule.measure(([v, inputs[1]],), {}, None, None))
        counts = [0] * 5
        rule.flush(counts)
        self.assertEqual(counts, [4, 24, 9, 0, 0])
        self.assertEqual(rule.stats["deferred"], 2)
        self.assertFalse(rule.pending)
        rule.pending.append(rule.batch.capture(inputs))
        mask.zero_()
        with self.assertRaisesRegex(Unsupported, "mutated"):
            rule.flush(counts)
        self.assertFalse(rule.pending)
        self.assertEqual(counts, [4, 24, 9, 0, 0])

    def test_reused_text_and_view_masks_preserve_each_step(self):
        gate = torch.tensor([True])
        text = torch.tensor([[True, False, False, False]])
        target = torch.zeros(1, 2, 3)
        ids = torch.ones_like(text, dtype=torch.long)
        inputs = (torch.zeros(1, 3, 8, 8), gate, ids, text, target)
        probe = Probe(torch.nn.Identity())
        with probe:
            mask = torch.cat([gate[:, None].expand(-1, 4), text], dim=1)
            valid = torch.cat([mask, torch.ones(1, 2, dtype=torch.bool)], dim=1)
            valid.cumsum(dim=1)

        rule = InputRule()
        counts = [0] * 5
        rule.pending.append(rule.measure(inputs, {}, probe, target))
        rule.flush(counts)
        # Two forwards reuse the same buffers before the next report.
        for position in (1, 2):
            text[0, position] = True
            gate.logical_not_()
            rule.pending.append(rule.measure(inputs, {}, None, target))
        rule.flush(counts)
        self.assertEqual(counts, [6, 8, 0, 6, 0])

    def test_fusion_variable_prompt_width_and_padding(self):
        def inputs(n):
            ids = torch.zeros(1, n, dtype=torch.long)
            return [
                ids,
                ids.clone(),
                ids.bool().logical_not(),
                torch.zeros(1, 3),
                torch.zeros(1, 2, 2),
                torch.zeros(1, 6, 8, 8),
            ]

        plan = ((2, (3,), (2, 2), (6, 8, 8)), 5)
        batch = MaskBatch(fusion, plan, inputs(7))
        rows = []
        expected = [0] * 4
        for n in range(7, 39):
            xs = inputs(n)
            xs[2][0, -1] = False
            rows.append(batch.capture(xs))
            self.assertIsNotNone(rows[-1])
            expected = [a + b for a, b in zip(expected, fusion(xs, plan)[1])]
        self.assertEqual(list(batch.reduce(rows)[:4]), expected)
        self.assertIsNone(batch.capture(inputs(4)))
        changed = inputs(7)
        changed[-1] = torch.ones(1, 3, 8, 8)
        self.assertIsNone(batch.capture(changed))

    def test_packed_action_gate_excludes_nonzero_padding(self):
        embedding = torch.nn.Embedding(8, 2)

        def inputs(n):
            ids = torch.tensor([[1, 1] + [0] * (n - 2)])
            gate = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
            return [
                ids,
                torch.ones_like(ids),
                torch.ones_like(gate),
                gate,
                torch.zeros(1, 1, 2),
                torch.zeros(8, 4),
                torch.tensor([[1, 2, 4]]),
            ]

        xs = inputs(6)
        p = Probe(embedding)
        with p:
            embedding(xs[0]).masked_scatter((xs[0] == 1).unsqueeze(-1), torch.zeros(2, 2))
            xs[2].sum()
            xs[3].any(dim=-1)
        plan, initial = packed(xs, p)
        self.assertEqual(initial, (4, 2, 1, 1))
        batch = MaskBatch(packed, plan, xs)
        rows = [batch.capture(inputs(n)) for n in (6, 7, 8)]
        self.assertEqual(batch.reduce(rows), (15, 6, 3, 3, False))
        # A distinct patch count needs the original full validator.
        xs[5] = torch.zeros(12, 4)
        self.assertIsNone(batch.capture(xs))

    def test_same_shape_inputs_keep_their_slots_when_mapping_order_changes(self):
        embedding = torch.nn.Embedding(8, 2)
        ids = torch.tensor([[1, 1, 0, 0, 0, 0]])
        xs = {
            "a": ids,
            "b": torch.ones_like(ids),
            "c": torch.ones(1, 2, 2),
            "d": torch.ones(1, 2, 2),
            "e": torch.zeros(1, 1, 2),
            "f": torch.zeros(8, 4),
            "g": torch.tensor([[1, 2, 4]]),
        }
        p = Probe(embedding)
        with p:
            embedding(ids).masked_scatter((ids == 1).unsqueeze(-1), torch.zeros(2, 2))
            xs["d"].any(dim=-1)
        rule = InputRule()
        initial = rule.measure((xs,), {}, p, None)
        self.assertEqual(initial[:4], (4, 2, 2, 1))
        swapped = dict(reversed(list(xs.items())))
        row = rule.measure((swapped,), {}, None, None)
        self.assertEqual(rule.batch.reduce([row]), initial)
        swapped["z"] = swapped.pop("b")
        with self.assertRaisesRegex(Unsupported, "slots changed"):
            rule.measure((swapped,), {}, None, None)
        with p:
            xs["c"].any(-1)
        with self.assertRaisesRegex(Unsupported, "ambiguous packed row mask"):
            packed(list(xs.values()), p)

    def test_inference_buffers_use_immediate_path(self):
        with torch.inference_mode():
            mask = torch.ones(1, 2, dtype=torch.bool)
        batch = MaskBatch(prefix, (None, 0, 1, 1), [mask])
        self.assertIsNone(batch.capture([mask]))

    def test_invalid_modality_is_flagged_before_ranks_can_cancel_it(self):
        with patch("torch.nn.modules.module.register_module_forward_pre_hook"):
            meter = Meter()
        meter.rule = InputRule()
        meter.counts = [-2, 2, 1, 1, 0]
        meter.replicas = Mock()
        # A positive sum on the second rank must not mask this rank's failure.
        meter.replicas.collect.side_effect = lambda v, *_: [v[0] + 8, *v[1:]]
        with patch.object(meter, "reject") as reject:
            meter.publish()
        self.assertEqual(meter.replicas.collect.call_args.args[0][4], 1)
        reject.assert_called_once_with("mask projection and position count disagree", "unsupported")
