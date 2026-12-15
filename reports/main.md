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
