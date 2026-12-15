# 0005 — Forgetting check: 500 HellaSwag + 500 PIQA questions

Date: 2026-12-14 (decided while re-checking the plan), measured 2026-12-15. Status: accepted.

**Decision.** Each run's forgetting check (does training damage general skills?) scores 500 HellaSwag and 500 PIQA questions, two standard multiple-choice common-sense quizzes, through lm-evaluation-harness, at fixed random positions picked with seed 0, in batches of 16.

**Why.**

| Point | Evidence |
|---|---|
| The model must score clearly above chance, or a drop cannot show | Gemma 3 270M's model page: HellaSwag 37.7% (chance 25%), PIQA 66.2% (chance 50%); ARC-Challenge 28.2% and WinoGrande 52.3% are near chance; MMLU is not reported |
| Enough questions to see a change | Noise band ±9.5 points at 100 questions, about ±4 at 500 |
| Affordable per run | Measured 135 s for 500 + 500 with batches of 16 (50 + 50 took 75 s one at a time, 56 s in batches of 16) |
| Fixed questions, spread over the quiz | lm-eval's `--limit` takes the first questions, and on a group task such as MMLU counts per sub-task; `samples` picks exact positions |

**Alternatives.**

| Option | Why not |
|---|---|
| 100 MMLU + 100 HellaSwag (the first plan) | MMLU is likely near chance for this model; 100 questions are too noisy |
| 200 + 200 | 83 s, but noise about ±6.6 points |
