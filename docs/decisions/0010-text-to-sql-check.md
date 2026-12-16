# 0010 — A second task, text-to-SQL, to check the results

Date: 2026-12-15. Status: accepted.

**Decision.** The 16 methods of the main experiment run again, unchanged, on text-to-SQL (`b-mc2/sql-create-context`, pinned at `9d80a6a118b838d9defc3798d659a54a2ac2ff37`): write the SQLite query that answers a question about the tables described. `configs/experiments/sql.yaml` reuses the main experiment's jobs (`jobs_from: main.yaml`) and sets only `task: sql`.

| Part | Text-to-SQL | Why |
|---|---|---|
| Sizes | 1,000 training, 300 check, 1,000 test, from the one file; repeated (question, table) pairs kept together | Same as Banking77. Checked: no test question's wording also in training |
| Right answer | The query read from the answer, cleaned, equals the cleaned reference. Cleaning: lower case and spacing outside quotes only, `"…"` and `'…'` alike, no trailing `;` | 81% of answers hold a quoted value whose case matters. All 78,577 reference queries match themselves after reading |
| Lengths | 160 answer tokens, 320 training tokens | Measured: longest answer 143 tokens (2,000 random rows), longest training answer 128, longest question with tables 95 |
| Batch | 4 messages per pass, 2 passes per update: every update still uses 8 messages, as on Banking77 | Measured on full fine-tuning with the longest training sequences (172–225 tokens): 8 per pass, the GPU's highest allocation 12.2 GB, free memory fell to 2.5 GB (the governor's floor), 2.7 s per update; 4 × 2, 9.5 GB, about 3.0 s per update. Memory, not speed, stopped runs on this shared Mac |
| Precision, recall, F1 | Not reported ("—") | Each query is its own answer; there is no label list to average over |

**Result (2026-12-16).** 15 of 16 methods ran (ORPO did not fit in memory and was skipped). The two tasks rank the methods much alike (Spearman +0.88), and 11 of 14 verdicts against LoRA agree. What did not carry over: on text-to-SQL, full fine-tuning, last 4 layers and continued pre-training do not beat LoRA.

**Limits.** Exact match is strict: two different correct queries count as one wrong, for every method alike. The tables hold no data, so the queries cannot be run to compare results.
