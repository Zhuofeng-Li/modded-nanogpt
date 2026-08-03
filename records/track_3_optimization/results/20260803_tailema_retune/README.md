# Track 3: earlier Tail-EMA retune — 2670 steps (n=8)

## Summary

This is a three-parameter readout retune of the accepted result #46 / PR #328.
The training algorithm is unchanged. Tail-EMA starts earlier, uses a slightly longer
horizon, and places more weight on the EMA model:

| parameter | result #46 | this result |
|---|---:|---:|
| `TAILEMA_START` | 2400 | **2000** |
| `TAILEMA_TAU` | 150 | **184.203** |
| `TAILEMA_LAMBDA` | 0.6 | **0.71716** |

On eight non-cherry-picked H100 runs (seeds 0–7), the submitted Tail-EMA
readout first satisfies the Track 3 rule at step **2670**:

`(3.28 - 3.27833750) * sqrt(8) = 0.004702260 >= 0.004`.

Step 2665 is the immediately preceding fixed five-step boundary and fails:

`(3.28 - 3.27860625) * sqrt(8) = 0.003942120 < 0.004`.

This lowers the currently merged result #46 from 2690 to 2670 steps. It is a
valid lower-step result under the benchmark's target test. Using the README's
separate pairwise heuristic, however, the evidence is not strong enough to call
the retune pairwise statistically significant versus #46 (`0.00178 < 0.004`).

## Result

| seed | step 2660 | step 2665 | step 2670 |
|---:|---:|---:|---:|
| 0 | 3.27768 | 3.27739 | 3.27713 |
| 1 | 3.27966 | 3.27936 | 3.27909 |
| 2 | 3.27739 | 3.27709 | 3.27681 |
| 3 | 3.27875 | 3.27845 | 3.27817 |
| 4 | 3.28024 | 3.27992 | 3.27966 |
| 5 | 3.27894 | 3.27867 | 3.27841 |
| 6 | 3.28005 | 3.27976 | 3.27946 |
| 7 | 3.27853 | 3.27821 | 3.27797 |
| **mean** | **3.27890500** | **3.27860625** | **3.27833750** |
| **(3.28 - mean) * sqrt(8)** | **0.003097128 (fail)** | **0.003942120 (fail)** | **0.004702260 (pass)** |

`summary.tsv` contains every five-step result from 2640 through the common stop
at 2700. `statistics.py` recomputes the table and the first passing step directly
from the raw logs.

## Rule compliance

1. **Dataset, batch, and architecture:** unchanged from Track 3. The runs use
   `kjj0/fineweb10B-gpt2`, global batch `8 * 64 * 1024` tokens, sequence length
   1024, and `GPT(vocab_size=50304, num_layers=12, model_dim=768)`.
2. **Training passes:** unchanged from the already accepted #46 trainer. There is
   one global-batch gradient computation and one optimizer update per step;
   microbatch accumulation only makes the global batch world-size independent.
3. **Target and significance:** n=8 seeds 0–7 pass the exact required expression
   at 2670, as shown above.
4. **Reproducibility:** every raw log embeds the complete 1069-line trainer with
   SHA-256 `7f8986948f8ca604f05d1900454e1c18be8ce5f21c3512ac9fb79d4ecc068f36`.
   The only imports are the Python standard library and PyTorch; all optimizer
   implementations are included in the trainer.
5. **No validation-based stopping:** all eight runs used the same predeclared
   `STOP_STEP=2700`. No per-seed decision was made from validation loss.

## Reproduction

Download the standard Track 3 data, then run each seed with the fixed 2900-step
schedule and common 2700-step stop:

```bash
STOP_STEP=2700 torchrun --standalone --nproc_per_node=1 \
  train_gpt_tailema_retune.py --seed 0
```

Repeat only the seed argument for seeds 1–7. The submitted standalone trainer
hardcodes the three retuned defaults. The raw logs were generated from the same
trainer source with the equivalent fixed environment overrides:

```text
TAILEMA_START=2000
TAILEMA_TAU=184.203
TAILEMA_LAMBDA=0.71716
```

The runs used one NVIDIA H100 80GB GPU per seed, PyTorch
`2.13.0a0+8145d630e8.nv26.06`, CUDA 13.3, and the same immutable container for
all seeds. The global batch is independent of world size.

## Files

- `train_gpt_tailema_retune.py`: self-contained reproduction trainer.
- `H100_seed{0..7}.txt`: raw logs, each embedding the complete executed source.
- `summary.tsv`: per-seed losses, means, and formal significance values.
- `statistics.py`: standard-library-only checker for the submitted logs.

## Provenance

This result inherits the accepted SOAP-Muon + RowFloor + Cautious Weight Decay
+ Tail-EMA stack from result #46 / PR #328. Tail-EMA entered this lineage through
PR #325. The contribution here is only the fixed three-parameter Tail-EMA retune;
no novelty is claimed for the inherited optimizer stack. The search, experiment
orchestration, analysis, and submission were performed by Codex under human
direction.
