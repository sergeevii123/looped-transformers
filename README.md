# looped-transformers
Exploring latent reasoning in looped transformers through controlled experiments and mechanistic interpretability.

Does a transformer learn one lookup per layer? Does reusing the same weights change that?

## Start here

Use Python 3.11 or 3.12 and a CPU. Run from the repo root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python task.py
python -m unittest test_lab.Data
```

Each input contains a permutation followed by a query. For example, with table
`[2, 0, 3, 1]` and query `0`, three lookups give **0 → 2 → 3 → 1**.
The model sees the table and query. Only the final answer (1) enters the loss.
The dataset keeps the other answers for you to inspect later. Each run uses a
fixed hop count. The input never tells the model how many hops to take.

## Build it in stages

The exercise tests intentionally raise errors until you fill in the relevant TODO.
Run each check separately.

1. **Block** in `model.py`. Keep the residual stream width constant.
   Why must the output have the same shape as the input?
   Run `python -m unittest test_lab.Exercises.test_block`.
2. **Plain Walker**. Use four independent Block instances. What information
   distinguishes the value at index 2 from the value at index 5?
   Run `python -m unittest test_lab.Exercises.test_plain`, then
   `python train.py --hops 1`. If stuck, try overfitting one fixed batch.
3. **Looped Walker**. Reuse one Block four times. Keep the query, width and
   readout identical. Run `python -m unittest test_lab.Exercises.test_loop`.
   Predict how the parameter count will change before running the comparison.
4. **Linear probes**. Implement `probe_grid` in `probes.py`. Start with one
   cell. Can you recover the start node from the embedding at depth zero?
   Then fill the grid and plot a heatmap with depth on rows and hop on columns.

## Compare the models

```sh
python train.py --hops 3 --steps 3000 --seed 0
python train.py --hops 3 --steps 3000 --seed 0 --shared
```

Each command saves weights locally. Rebuild Walker with the matching shared flag
and use load_state_dict with torch.load(path, weights_only=True). Use collect
with seeds 70 and 71 for probe training and evaluation. The training budget is
a starting point. Try two hops if three proves difficult.

| Run | Seed | Parameters | Steps | Validation accuracy | Seconds |
|---|---|---|---|---|---|
| Plain | 0 | | | | |
| Loop | 0 | | | | |

Repeat with seeds 1 and 2. Both models make four block calls per example, so
they have similar forward FLOPs. Sharing saves parameters and optimizer memory.
Measure runtime separately. Neither model generates a textual scratchpad.

## Try to disprove your interpretation

- Uniform guessing gives 12.5%. Also score copying the start node. Short permutation
  cycles can bring you back to the start. Report results separately for paths with
  all distinct nodes, keeping the same subset for both models.
- Compare against a frozen random model and shuffled training labels. A probe
  can recover information that the model never uses. A diagonal in the grid is
  a hypothesis, not a required outcome.
- For a causal test, pair two queries on the same table with different answers.
  Replace the recipient's query vector with the donor's after one block call.
  Measure the change in donor minus recipient answer logits. Compare with a
  self-patch and sweep depth. For a shared block, count calls. Editing a saved
  trace after the forward pass cannot affect the prediction.
- Stretch goal: use the same checkpoint with extra loops. Does it keep following
  pointers, stabilize on the trained answer, or lose accuracy? Score both the
  trained target and the next hop. Extra loops need not help.
