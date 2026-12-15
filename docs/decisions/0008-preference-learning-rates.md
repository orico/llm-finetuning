# 0008 — DPO and GRPO train at small learning rates

Date: 2026-12-15. Status: accepted.

**Decision.** DPO and GRPO start from the finished LoRA run (run 5), which already answers 66.8% of the test messages correctly. They train new LoRA add-ons at a much smaller learning rate than plain LoRA training: DPO at 5e-6 and GRPO at 1e-5, instead of the 2e-4 that decision 0007 sets for LoRA. ORPO and KTO keep 2e-4, because they start from the untrained model and have to learn all 77 intent names from scratch.

**Why.** The first DPO and GRPO runs used 2e-4 and damaged the model they started from:

| Run | Learning rate | Accuracy | Unreadable answers (of 1,000) | Example answer |
|---|---|---|---|---|
| LoRA (the starting point) | 2e-4 | 66.8% | 68 | `card_arrival` |
| DPO, first run | 2e-4 | 2.7% | 954 | `why_verify_why_not_getting_why_not_getting_...` |
| GRPO, first run | 2e-4 | 50.0% | 192 | `pendingcard_payment` |

(Measured from the runs' saved answers. The first runs are `20261215T094741Z-dpo-a072fc1e` and `20261215T100345Z-grpo-545295ee`; both folders are kept.)

DPO pushes the chance of the rejected answer down. With a large step it can push every answer's chance down and the model starts writing made-up names, which is what happened here. TRL, the library used, defaults to 1e-6 for DPO, KTO, ORPO and GRPO. That value is meant for training every weight; training only add-ons usually takes a somewhat larger rate. 5e-6 for DPO and 1e-5 for GRPO are in the range TRL's own LoRA examples use (from my knowledge of those examples, not checked again here).

**Not tuned.** This is one choice per method, not a search. Suggestion S1 (three learning rates) would test it properly.
