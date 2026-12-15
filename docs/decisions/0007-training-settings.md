# 0007 — Training settings shared by every trained method

Date: 2026-12-15. Status: accepted.

**Decision.**

| Setting | Value | Why |
|---|---|---|
| Passes over the 1,000 training messages | 2 | The plan's budget: minutes per run |
| Batch size | 8 messages | 250 steps in total; fits easily in memory |
| Learning rate | Full 2e-5; last 4 layers 1e-4; LoRA, QLoRA, DoRA 2e-4; IA3 3e-3; prompt tuning 3e-2 | Common starting points: small when every weight moves, larger the fewer weights change. Not tuned; suggestion S1 tries three rates |
| Warm-up | Learning rate ramps up over the first 3% of steps, then falls linearly to zero | The Transformers default schedule with a short ramp |
| LoRA and DoRA | Rank 16, alpha 32, on every linear layer | Widely used defaults for small models |
| IA3 | Scaling vectors on the key, value and feed-forward down projections | PEFT's usual targets for this model family |
| Prompt tuning | 20 virtual words, started from the text "Sort this bank customer's message into its intent:" | Starting from words trains faster than starting from noise |
| Loss | On the answer (intent name) only, not on the question | The question is the same for every message |
| Check set | Loss on the 300 check messages twice per pass; the saved copy with the lowest loss is kept as the result | Picks the best copy without touching the test set |
| Checkpoints | Saved at every check (4 per run); never deleted while the run may resume, deleted once it is done (decision 0009) | Resume after a stop; nothing is lost |

**Measured** on a quick check (40 messages, 1 pass, 5 steps): LoRA trains 1.40% of the weights (3.8 million of 271.9 million) and saves 48.6 MB; full fine-tuning saves 1.1 GB.
