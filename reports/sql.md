# Results: sql

![chart](figures/sql.png)

| Method | Learns from | Weights changed | Accuracy (±95% band) | Gain over zero-shot | Macro-F1 | Unreadable answers | HellaSwag (change) | PIQA (change) | Weights trained | Saved weights | Training time | Run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zero-shot | none | none | 0.7% (±0.5) | +0.0 | — | 4 | 31.4% (+0.0) | 67.8% (+0.0) | — | — | — | `20261215T170511Z-zero-shot-dfd6c26d` |
| five-shot | none | none | 11.8% (±2.0) | +11.1 (beyond noise) | — | 1 | 31.4% (+0.0) | 67.8% (+0.0) | — | — | — | `20261215T171031Z-five-shot-ec13ec2a` |
| zero-shot-4bit | none | none | 0.0% (±0.0) | -0.7 (beyond noise) | — | 1 | 31.2% (-0.2) | 66.2% (-1.6) | — | — | — | `20261215T175948Z-zero-shot-4bit-2c2a75d1` |
| lora | supervised | lora | 59.9% (±3.0) | +59.2 (beyond noise) | — | 1 | 30.2% (-1.2) | 67.0% (-0.8) | 1.396% | 15.2 MB | 13.0 min | `20261215T172053Z-lora-e893bf71` |
| full | supervised | full | 61.2% (±3.0) | +60.5 (beyond noise) | — | 1 | 28.8% (-2.6) | 66.0% (-1.8) | 100.000% | 1,072.4 MB | 16.2 min | `20261215T174014Z-full-0f9e8a1d` |
| last-layers | supervised | last-layers | 43.1% (±3.1) | +42.4 (beyond noise) | — | 2 | 30.6% (-0.8) | 68.8% (+1.0) | 8.316% | 1,072.4 MB | 11.9 min | `20261215T174111Z-last-layers-0ffd9c9b` |
| qlora | supervised | qlora | 54.0% (±3.1) | +53.3 (beyond noise) | — | 3 | 29.4% (-2.0) | 63.4% (-4.4) | 1.416% | 15.2 MB | 4.8 min | `20261215T180545Z-qlora-3474d961` |
| dora | supervised | dora | 59.8% (±3.0) | +59.1 (beyond noise) | — | 1 | 30.2% (-1.2) | 66.8% (-1.0) | 1.442% | 15.7 MB | 14.0 min | `20261215T181508Z-dora-847cc744` |
| ia3 | supervised | ia3 | 30.3% (±2.8) | +29.6 (beyond noise) | — | 1 | 30.2% (-1.2) | 68.2% (+0.4) | 0.017% | 0.2 MB | 10.9 min | `20261215T184142Z-ia3-13cae46c` |
| prompt-tuning | supervised | prompt-tuning | 23.5% (±2.6) | +22.8 (beyond noise) | — | 1 | 29.0% (-2.4) | 62.0% (-5.8) | 0.005% | 0.1 MB | 12.3 min | `20261215T185920Z-prompt-tuning-6b72b63f` |
| distillation | distillation | lora | 28.4% (±2.8) | +27.7 (beyond noise) | — | 2 | 30.2% (-1.2) | 67.0% (-0.8) | 1.396% | 15.2 MB | 11.3 min | `20261215T193841Z-distillation-bdbbca69` |
| continued-pretraining | continued-pretraining | lora | 61.0% (±3.0) | +60.3 (beyond noise) | — | 0 | 30.8% (-0.6) | 66.2% (-1.6) | 1.396% | 15.2 MB | 23.9 min | `20261215T202159Z-continued-pretraining-42a2d314` |
| kto | kto | lora | 34.3% (±2.9) | +33.6 (beyond noise) | — | 1 | 31.0% (-0.4) | 69.0% (+1.2) | 1.396% | 15.2 MB | 45.9 min | `20261215T205157Z-kto-38a7add6` |
| dpo | dpo | lora | 59.1% (±3.0) | +58.4 (beyond noise) | — | 1 | 30.2% (-1.2) | 66.8% (-1.0) | 1.396% | 1,072.4 MB | 21.3 min | `20261215T214434Z-dpo-f4b9302b` |
| grpo | grpo | lora | 58.7% (±3.1) | +58.0 (beyond noise) | — | 1 | 30.0% (-1.4) | 67.0% (-0.8) | 1.396% | 1,072.4 MB | 7.7 min | `20261215T221128Z-grpo-49ec775f` |

Accuracy on 1,000 Text-to-SQL test questions; band = 1.96 x sqrt(p(1-p)/n). A gain is "beyond noise" when it exceeds the combined band of both runs. HellaSwag and PIQA: 500 fixed questions each; the change is in points against zero-shot (untrained). Test scores are worked out again from each run's saved answers with the current answer reader.

## Which differences are real

| | Method | Accuracy | Precision | Recall | F1 | Better than zero-shot? (adjusted p) | Messages right only here / only with lora | vs lora: adjusted p, accuracy | vs lora: F1 difference [95% range] | vs lora: adjusted p, F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 🟡 | full | 61.2% | — | — | — | yes (< 0.001) | 79 / 66 | 1 | — | — |
| 🟡 | continued-pretraining | 61.0% | — | — | — | yes (< 0.001) | 80 / 69 | 1 | — | — |
| ⚪ | lora | 59.9% | — | — | — | yes (< 0.001) | — | — | — | — |
| 🟡 | dora | 59.8% | — | — | — | yes (< 0.001) | 9 / 10 | 1 | — | — |
| 🟡 | dpo | 59.1% | — | — | — | yes (< 0.001) | 31 / 39 | 1 | — | — |
| 🟡 | grpo | 58.7% | — | — | — | yes (< 0.001) | 26 / 38 | 0.84 | — | — |
| 🔴 | qlora | 54.0% | — | — | — | yes (< 0.001) | 59 / 118 | < 0.001 | — | — |
| 🔴 | last-layers | 43.1% | — | — | — | yes (< 0.001) | 42 / 210 | < 0.001 | — | — |
| 🔴 | kto | 34.3% | — | — | — | yes (< 0.001) | 48 / 304 | < 0.001 | — | — |
| 🔴 | ia3 | 30.3% | — | — | — | yes (< 0.001) | 26 / 322 | < 0.001 | — | — |
| 🔴 | distillation | 28.4% | — | — | — | yes (< 0.001) | 24 / 339 | < 0.001 | — | — |
| 🔴 | prompt-tuning | 23.5% | — | — | — | yes (< 0.001) | 26 / 390 | < 0.001 | — | — |
| 🔴 | five-shot | 11.8% | — | — | — | yes (< 0.001) | 11 / 492 | < 0.001 | — | — |
| 🔴 | zero-shot | 0.7% | — | — | — | — | 1 / 593 | < 0.001 | — | — |
| 🔴 | zero-shot-4bit | 0.0% | — | — | — | no (0.016) | 0 / 599 | < 0.001 | — | — |

🟢 significantly better than lora, 🟡 no significant difference, 🔴 significantly worse, ⚪ lora itself; decided by accuracy at adjusted p < 0.05. Precision, recall and F1 are worked out per intent, then averaged. Accuracy: McNemar's exact test on the messages the two methods disagree on. F1: paired bootstrap, the 1,000 test messages drawn again 2,000 times. p-values corrected with Holm's method for the number of methods compared.
