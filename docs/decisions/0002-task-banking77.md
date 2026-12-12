# 0002 — Task: Banking77

Date: 2026-12-12. Status: accepted.

**Decision.** One task for the main experiment: Banking77 (`PolyAI/banking77`), sorting a bank customer's message into one of 77 intents.

**Why.**

| Reason | Detail |
|---|---|
| The model is bad at it untrained | 77 labels to choose from |
| Training helps clearly and fast | Classification suits a 270M model |
| Short texts | Mean 59 characters per message (Hugging Face dataset API) → fastest runs |
| Exact automatic scoring | One label, right or wrong; also gives the reward checker for GRPO and wrong answers for DPO, ORPO and KTO |
| Authoritative | PolyAI, ACL NLP4ConvAI workshop 2020; 10,003 train / 3,080 test rows |

**Alternatives** (kept as optional suggestions): PubMedQA (long texts, slower), `b-mc2/sql-create-context` (a community remix, not authoritative), GSM8K (likely near 0% for this model even after training).
