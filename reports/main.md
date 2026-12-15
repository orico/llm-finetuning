# Results: main

![chart](figures/main.png)

| Method | Learns from | Weights changed | Accuracy (±95% band) | Gain over zero-shot | Macro-F1 | Unreadable answers | HellaSwag (change) | PIQA (change) | Weights trained | Saved weights | Training time | Run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zero-shot | none | none | 1.3% (±0.7) | +0.0 | 0.000 | 0 | 31.4% (+0.0) | 67.8% (+0.0) | — | — | — | `20261215T053205Z-zero-shot-8d2cdb67` |
| five-shot | none | none | 11.3% (±2.0) | +10.0 (beyond noise) | 0.131 | 692 | 31.4% (+0.0) | 67.8% (+0.0) | — | — | — | `20261215T055209Z-five-shot-4c6f2f4f` |
| zero-shot-4bit | none | none | 3.5% (±1.1) | +2.2 (beyond noise) | 0.038 | 874 | 31.2% (-0.2) | 66.2% (-1.6) | — | — | — | `20261215T141345Z-zero-shot-4bit-3159be38` |
| lora | supervised | lora | 68.2% (±2.9) | +66.9 (beyond noise) | 0.690 | 49 | 32.2% (+0.8) | 68.6% (+0.8) | 1.396% | 15.2 MB | 2.8 min | `20261215T060242Z-lora-a04821db` |
| full | supervised | full | 79.4% (±2.5) | +78.1 (beyond noise) | 0.803 | 30 | 32.8% (+1.4) | 68.6% (+0.8) | 100.000% | 1,072.4 MB | 4.1 min | `20261215T071128Z-full-02e3f236` |
| last-layers | supervised | last-layers | 73.7% (±2.7) | +72.4 (beyond noise) | 0.754 | 52 | 31.2% (-0.2) | 70.0% (+2.2) | 8.316% | 1,072.4 MB | 6.3 min | `20261215T072432Z-last-layers-55138432` |
| qlora | supervised | qlora | 45.5% (±3.1) | +44.2 (beyond noise) | 0.481 | 267 | 30.6% (-0.8) | 67.4% (-0.4) | 1.416% | 15.2 MB | 3.1 min | `20261215T073433Z-qlora-282fedd0` |
| dora | supervised | dora | 67.7% (±2.9) | +66.4 (beyond noise) | 0.687 | 53 | 32.2% (+0.8) | 68.6% (+0.8) | 1.442% | 15.7 MB | 8.1 min | `20261215T074034Z-dora-0c040b31` |
| ia3 | supervised | ia3 | 15.7% (±2.3) | +14.4 (beyond noise) | 0.203 | 751 | 31.6% (+0.2) | 69.8% (+2.0) | 0.017% | 0.2 MB | 6.1 min | `20261215T075526Z-ia3-b9059c40` |
| prompt-tuning | supervised | prompt-tuning | 7.9% (±1.7) | +6.6 (beyond noise) | 0.101 | 888 | 29.8% (-1.6) | 66.4% (-1.4) | 0.005% | 0.1 MB | 7.8 min | `20261215T080508Z-prompt-tuning-80c78abf` |
| distillation | distillation | lora | 44.7% (±3.1) | +43.4 (beyond noise) | 0.417 | 45 | 32.0% (+0.6) | 68.8% (+1.0) | 1.396% | 15.2 MB | 5.9 min | `20261215T082109Z-distillation-e82ea86b` |
| continued-pretraining | continued-pretraining | lora | 71.8% (±2.8) | +70.5 (beyond noise) | 0.727 | 40 | 31.2% (-0.2) | 66.8% (-1.0) | 1.396% | 15.2 MB | 14.2 min | `20261215T083055Z-continued-pretraining-9524673f` |
| orpo | orpo | lora | 59.2% (±3.0) | +57.9 (beyond noise) | 0.632 | 172 | 30.0% (-1.4) | 66.6% (-1.2) | 1.396% | 15.2 MB | 0.6 min | `20261215T084905Z-orpo-573081c4` |
| kto | kto | lora | 25.9% (±2.7) | +24.6 (beyond noise) | 0.319 | 684 | 32.2% (+0.8) | 70.6% (+2.8) | 1.396% | 15.2 MB | 25.5 min | `20261215T091822Z-kto-961bb7dc` |
| dpo | dpo | lora | 69.5% (±2.9) | +68.2 (beyond noise) | 0.704 | 44 | 32.0% (+0.6) | 68.8% (+1.0) | 1.396% | 1,072.4 MB | 9.8 min | `20261215T115140Z-dpo-e503e2d3` |
| grpo | grpo | lora | 68.4% (±2.9) | +67.1 (beyond noise) | 0.692 | 48 | 32.0% (+0.6) | 68.8% (+1.0) | 1.396% | 1,072.4 MB | 5.4 min | `20261215T120611Z-grpo-cc88248f` |

Accuracy on 1,000 official Banking77 test messages; band = 1.96 x sqrt(p(1-p)/n). A gain is "beyond noise" when it exceeds the combined band of both runs. HellaSwag and PIQA: 500 fixed questions each; the change is in points against zero-shot (untrained). Test scores are worked out again from each run's saved answers with the current answer reader.

## Which differences are real

| | Method | Accuracy | Precision | Recall | F1 | Better than zero-shot? (adjusted p) | Messages right only here / only with lora | vs lora: adjusted p, accuracy | vs lora: F1 difference [95% range] | vs lora: adjusted p, F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 🟢 | full | 79.4% | 0.837 | 0.794 | 0.803 | yes (< 0.001) | 144 / 32 | < 0.001 | +0.113 [+0.088, +0.139] | < 0.001 |
| 🟢 | last-layers | 73.7% | 0.808 | 0.737 | 0.754 | yes (< 0.001) | 130 / 75 | < 0.001 | +0.064 [+0.038, +0.091] | < 0.001 |
| 🟢 | continued-pretraining | 71.8% | 0.773 | 0.718 | 0.727 | yes (< 0.001) | 91 / 55 | 0.014 | +0.037 [+0.013, +0.060] | < 0.001 |
| 🟡 | dpo | 69.5% | 0.758 | 0.695 | 0.704 | yes (< 0.001) | 30 / 17 | 0.24 | +0.014 [-0.000, +0.028] | 0.15 |
| 🟡 | grpo | 68.4% | 0.757 | 0.684 | 0.692 | yes (< 0.001) | 34 / 32 | 0.9 | +0.002 [-0.015, +0.018] | 0.82 |
| ⚪ | lora | 68.2% | 0.758 | 0.682 | 0.690 | yes (< 0.001) | — | — | — | — |
| 🟡 | dora | 67.7% | 0.757 | 0.677 | 0.687 | yes (< 0.001) | 4 / 9 | 0.53 | -0.003 [-0.010, +0.003] | 0.74 |
| 🔴 | orpo | 59.2% | 0.755 | 0.592 | 0.632 | yes (< 0.001) | 42 / 132 | < 0.001 | -0.058 [-0.086, -0.035] | < 0.001 |
| 🔴 | qlora | 45.5% | 0.645 | 0.455 | 0.481 | yes (< 0.001) | 41 / 268 | < 0.001 | -0.209 [-0.238, -0.179] | < 0.001 |
| 🔴 | distillation | 44.7% | 0.488 | 0.447 | 0.417 | yes (< 0.001) | 49 / 284 | < 0.001 | -0.273 [-0.302, -0.242] | < 0.001 |
| 🔴 | kto | 25.9% | 0.553 | 0.259 | 0.319 | yes (< 0.001) | 13 / 436 | < 0.001 | -0.371 [-0.400, -0.340] | < 0.001 |
| 🔴 | ia3 | 15.7% | 0.459 | 0.157 | 0.203 | yes (< 0.001) | 4 / 529 | < 0.001 | -0.487 [-0.518, -0.455] | < 0.001 |
| 🔴 | five-shot | 11.3% | 0.280 | 0.113 | 0.131 | yes (< 0.001) | 15 / 584 | < 0.001 | -0.559 [-0.587, -0.525] | < 0.001 |
| 🔴 | prompt-tuning | 7.9% | 0.281 | 0.079 | 0.101 | yes (< 0.001) | 6 / 609 | < 0.001 | -0.589 [-0.615, -0.553] | < 0.001 |
| 🔴 | zero-shot-4bit | 3.5% | 0.109 | 0.035 | 0.038 | yes (< 0.001) | 7 / 654 | < 0.001 | -0.652 [-0.675, -0.618] | < 0.001 |
| 🔴 | zero-shot | 1.3% | 0.000 | 0.013 | 0.000 | — | 3 / 672 | < 0.001 | -0.690 [-0.709, -0.656] | < 0.001 |

🟢 significantly better than lora, 🟡 no significant difference, 🔴 significantly worse, ⚪ lora itself; decided by accuracy at adjusted p < 0.05. Precision, recall and F1 are worked out per intent, then averaged. Accuracy: McNemar's exact test on the messages the two methods disagree on. F1: paired bootstrap, the 1,000 test messages drawn again 2,000 times. p-values corrected with Holm's method for the number of methods compared.
