"""CPU graph discovery tests adapted from computing-metering@3d2a904."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is required for metering tests") from exc

from metering.layouts import fusion, packed, prefix
from metering.probe import Probe, Unsupported


class GraphRulesTest(unittest.TestCase):
    def test_prefix_counts_unpadded_text_and_action_steps(self):
        mask = torch.tensor([[True, True, False]])
        inputs = [
            mask,
            torch.zeros_like(mask, dtype=torch.long),
            torch.zeros(1, 4),
            torch.zeros(1, 3, 8, 8),
            torch.zeros(1, 2, 3),
        ]
        probe = Probe(torch.nn.Identity())
        with probe:
            gate = torch.ones(1, 1, dtype=torch.bool)
            head = torch.cat([gate.expand(-1, 4), mask, gate], dim=1)
            tail = torch.cat([torch.ones(1, 2, dtype=torch.bool)], dim=1)
            torch.cat([head, tail], dim=1)
            torch.cat([torch.zeros(1, n, 8) for n in (4, 3, 1)], dim=1)
            torch.cat([torch.zeros(1, 2, 8)], dim=1)

        plan, counts = prefix(inputs, probe)
        self.assertEqual(counts, (2, 4, 2, 0))
        inputs[0] = torch.ones_like(mask)
        self.assertEqual(prefix(inputs, plan)[1], (3, 4, 2, 0))
        inputs[-1] = torch.zeros(1, 3, 3)
        with self.assertRaises(Unsupported):
            prefix(inputs, plan)

    def test_fusion_counts_action_scalars_inside_sequence(self):
        mask = torch.ones(1, 9, dtype=torch.bool)
        ids = torch.zeros_like(mask, dtype=torch.long)
        images = torch.zeros(1, 6, 8, 8)
        inputs = [mask, ids, ids.clone(), torch.zeros(1, 4), torch.zeros(1, 2, 3), images]
        probe = Probe(torch.nn.Identity())
        with probe:
            extra = torch.cat([torch.zeros(1, 4, 8), torch.zeros(1, 1, 8)], dim=1)
            seq = torch.zeros(1, 9, 8)
            torch.cat([seq[:, :1], extra, seq[:, 1:]], dim=1)
            torch.cat([mask[:, :1], torch.ones(1, 5, dtype=torch.bool), mask[:, 1:]], dim=1)

        plan, counts = fusion(inputs, probe)
        self.assertEqual(counts, (3, 4, 6, 1))
        mask[:, -1] = False
        self.assertEqual(fusion(inputs, plan)[1], (2, 4, 6, 1))

    def test_packed_separates_visual_positions_and_skips_padded_actions(self):
        embedding = torch.nn.Embedding(4, 8)
        ids = torch.tensor([[0, 1, 1, 2, 3, 0]])
        gate = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
        inputs = [
            ids,
            torch.ones_like(ids),
            gate,
            torch.ones_like(gate),
            torch.zeros(1, 1, 2),
            torch.zeros(8, 4),
            torch.tensor([[1, 2, 4]]),
        ]
        probe = Probe(embedding)
        with probe:
            embedding(ids).masked_scatter((ids == 1).unsqueeze(-1), torch.zeros(2, 8))
            gate.sum()

        plan, counts = packed(inputs, probe)
        self.assertEqual(counts, (4, 2, 1, 1))
        inputs[1][:, -1] = 0
        gate.fill_(1)
        self.assertEqual(packed(inputs, plan)[1], (3, 2, 2, 1))
