import torch
from task import batch


@torch.no_grad()
def collect(model, seed, hops=3, size=1024):
    """Run on CPU. Use separate seeds for fitting and scoring probes."""
    model.eval()
    x, paths = batch(size, hops=hops, rng=torch.Generator().manual_seed(seed))
    _, states = model(x, trace=True)
    return states.detach(), paths


def probe_grid(train, test):
    """Each argument is a (states, paths) pair from collect.

    TODO 4. Return held-out linear classification accuracy [D+1,hops+1].
    Train a fresh linear classifier for each depth and target hop.
    """
    raise NotImplementedError("4. What can you decode at each depth?")
