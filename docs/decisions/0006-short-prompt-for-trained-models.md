# 0006 — Trained models get a short question; the baselines get the 77 intent names

Date: 2026-12-15. Status: accepted.

**Decision.** The two untrained baselines (zero-shot and 5-example) ask with an instruction that lists all 77 intent names, because they cannot know them otherwise. Every trained method trains and is tested with a short instruction without the list: the model learns the names from the answers it is trained on. Solved examples in the 5-example baseline are earlier turns of the same chat, so the list appears once.

**Measured** (Gemma 3 270M tokenizer and chat format, `ftbench data fetch`):

| Question | Tokens |
|---|---|
| With the 77 intent names (baseline zero-shot) | 562 |
| Same, plus 5 solved examples as earlier turns (baseline 5-example) | 693 |
| Same, but with the list repeated in every example (first version) | 3,403 |
| Short, no list (trained methods) | 39 |
| Customer message alone, average / longest | 14.4 / 97 |
| Intent name, average / longest | 6.9 / 17 |

**Why.** With the list, each training example would cost about 570 tokens instead of about 45, roughly 13 times the training time for no gain: a trained model must answer without being shown the options anyway.

**Alternatives.**

| Option | Why not |
|---|---|
| Same listed question for every method | About 13 times slower training; the list teaches a trained model nothing |
| No list for the baselines either | An untrained model cannot guess 77 exact names; the baselines would be near 0% by construction |
