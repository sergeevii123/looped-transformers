"""Random pointer chasing. Each row gets its own lookup table."""
import torch


def batch(size=64, nodes=8, hops=3, *, rng=None):
    """Return input [B,N+1] and ground truth [B,hops+1] including start."""
    table = torch.stack([torch.randperm(nodes, generator=rng) for _ in range(size)])
    start = torch.randint(nodes, (size, 1), generator=rng)
    path = [start]
    for _ in range(hops):
        path.append(table.gather(1, path[-1]))
    return torch.cat([table, start], dim=1), torch.cat(path, dim=1)


if __name__ == "__main__":
    x, paths = batch(4, rng=torch.Generator().manual_seed(42))
    for row, path in zip(x.tolist(), paths.tolist()):
        print(f"table {row[:-1]}   query {row[-1]}   path {path}   answer {path[-1]}")
