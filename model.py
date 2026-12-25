from torch import nn


class Block(nn.Module):
    def __init__(self, width=64, heads=4):
        super().__init__()
        # TODO 1. Define a pre-norm self-attention block with an MLP.
        # Use batch-first tensors. Full attention is fine for this task.

    def forward(self, x):
        """[batch, positions, width] -> same shape."""
        raise NotImplementedError("1. Implement Block")


class Walker(nn.Module):
    def __init__(self, shared=False, depth=4, nodes=8, width=64, heads=4):
        super().__init__()
        self.depth = depth
        self.shared = shared
        self.token = nn.Embedding(nodes, width)
        self.position = nn.Embedding(nodes + 1, width)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, nodes))
        # TODO 2. Register independent blocks for the baseline.
        # TODO 3. Support shared=True. Count the unique parameters.

    def forward(self, ids, *, trace=False):
        """Return logits [B,nodes] from the final query position.

        With trace=True return (logits, states). Stack the query vectors
        before readout at depth 0 (embedding) through depth D into [B,D+1,W].
        """
        raise NotImplementedError("2. Implement Walker")
