import unittest
import torch
from task import batch
from model import Block, Walker


class Data(unittest.TestCase):
    def test_paths(self):
        x, path = batch(32)
        self.assertEqual(x.shape, (32, 9))
        self.assertEqual(path.shape, (32, 4))
        self.assertTrue(torch.equal(x[:, -1], path[:, 0]))
        for row, route in zip(x.tolist(), path.tolist()):
            self.assertEqual(sorted(row[:-1]), list(range(8)))
            for src, dst in zip(route, route[1:]):
                self.assertEqual(row[src], dst)

    def test_replay(self):
        a, b = [batch(rng=torch.Generator().manual_seed(11)) for _ in range(2)]
        self.assertTrue(all(torch.equal(i, j) for i, j in zip(a, b)))


class Exercises(unittest.TestCase):
    def test_block(self):
        x = torch.randn(3, 9, 64)
        block = Block()
        y = block(x)
        self.assertEqual(y.shape, x.shape)
        y.square().mean().backward()
        self.assertTrue(any(p.grad is not None for p in block.parameters()))

    def check_walker(self, shared):
        net = Walker(shared=shared).eval()
        calls = []
        for module in net.modules():
            if isinstance(module, Block):
                module.register_forward_hook(lambda m, args, out: calls.append(id(m)))
        x, _ = batch(5)
        logits, states = net(x, trace=True)
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(set(calls)), 1 if shared else 4)
        self.assertEqual(logits.shape, (5, 8))
        self.assertEqual(states.shape, (5, 5, 64))
        torch.testing.assert_close(net.readout(states[:, -1]), logits)
        torch.testing.assert_close(net(x), logits)

    def test_plain(self):
        self.check_walker(False)

    def test_loop(self):
        self.check_walker(True)
