"""Small CPU harness. Complete model.py before running."""
import argparse
import torch
from torch.nn.functional import cross_entropy
from model import Walker
from task import batch


def run(shared, hops, steps, seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model = Walker(shared=shared)
    print("parameters", sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    train_rng = torch.Generator().manual_seed(seed + 10_000)
    val, truth = batch(512, hops=hops, rng=torch.Generator().manual_seed(-1))
    for step in range(1, steps + 1):
        x, path = batch(hops=hops, rng=train_rng)
        # Only the endpoint supervises training.
        loss = cross_entropy(model(x), path[:, -1])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                acc = (model(val).argmax(-1) == truth[:, -1]).float().mean()
            print(f"{step:5d}  loss {loss.item():.3f}  validation {acc.item():.1%}")
            model.train()
    name = "loop" if shared else "plain"
    torch.save(model.state_dict(), f"{name}-{hops}hop-{seed}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--hops", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    run(**vars(parser.parse_args()))
