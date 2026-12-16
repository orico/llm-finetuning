# Do the results hold? Banking77 and Text-to-SQL

| Method | Position on Text-to-SQL (on Banking77) | Text-to-SQL: accuracy | Text-to-SQL: vs lora | Banking77: accuracy | Banking77: vs lora | Same verdict? |
|---|---|---|---|---|---|---|
| full | 1 = (same) | 61.2% | 🟡 | 79.4% | 🟢 | **no** |
| continued-pretraining | 2 ↑ (was 3) | 61.0% | 🟡 | 71.8% | 🟢 | **no** |
| lora | 3 ↑ (was 6) | 59.9% | ⚪ | 68.2% | ⚪ | — |
| dora | 4 ↑ (was 7) | 59.8% | 🟡 | 67.7% | 🟡 | yes |
| dpo | 5 ↓ (was 4) | 59.1% | 🟡 | 69.5% | 🟡 | yes |
| grpo | 6 ↓ (was 5) | 58.7% | 🟡 | 68.4% | 🟡 | yes |
| qlora | 7 ↑ (was 8) | 54.0% | 🔴 | 45.5% | 🔴 | yes |
| last-layers | 8 ↓ (was 2) | 43.1% | 🔴 | 73.7% | 🟢 | **no** |
| kto | 9 ↑ (was 10) | 34.3% | 🔴 | 25.9% | 🔴 | yes |
| ia3 | 10 ↑ (was 11) | 30.3% | 🔴 | 15.7% | 🔴 | yes |
| distillation | 11 ↓ (was 9) | 28.4% | 🔴 | 44.7% | 🔴 | yes |
| prompt-tuning | 12 ↑ (was 13) | 23.5% | 🔴 | 7.9% | 🔴 | yes |
| five-shot | 13 ↓ (was 12) | 11.8% | 🔴 | 11.3% | 🔴 | yes |
| zero-shot | 14 ↑ (was 15) | 0.7% | 🔴 | 1.3% | 🔴 | yes |
| zero-shot-4bit | 15 ↓ (was 14) | 0.0% | 🔴 | 3.5% | 🔴 | yes |
| orpo | — | not run | — | 59.2% | 🔴 | — |

Same verdict against lora for 11 of 14 methods run on both tasks. Rank correlation of the 15 methods' accuracies (Spearman): +0.88 (p < 0.001, from 20,000 seeded shuffles); +1 would mean both tasks put the methods in exactly the same order.
