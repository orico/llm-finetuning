# Results: main

![chart](figures/main.png)

| Method | Learns from | Weights changed | Accuracy (±95% band) | Gain over zero-shot | Macro-F1 | Unreadable answers | HellaSwag (change) | PIQA (change) | Weights trained | Saved weights | Training time | Run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zero-shot | none | none | 1.3% (±0.7) | +0.0 | 0.000 | 0 | 31.4% (+0.0) | 67.8% (+0.0) | — | — | — | `20261215T053205Z-zero-shot-8d2cdb67` |
| five-shot | none | none | 10.7% (±1.9) | +9.4 (beyond noise) | 0.123 | 701 | 31.4% (+0.0) | 67.8% (+0.0) | — | — | — | `20261215T055209Z-five-shot-4c6f2f4f` |
| lora | supervised | lora | 66.8% (±2.9) | +65.5 (beyond noise) | 0.675 | 68 | 32.2% (+0.8) | 68.6% (+0.8) | 1.396% | 48.6 MB | 2.8 min | `20261215T060242Z-lora-a04821db` |
| full | supervised | full | 77.4% (±2.6) | +76.1 (beyond noise) | 0.781 | 53 | 32.8% (+1.4) | 68.6% (+0.8) | 100.000% | 1,105.8 MB | 4.1 min | `20261215T071128Z-full-02e3f236` |
| last-layers | supervised | last-layers | 72.1% (±2.8) | +70.8 (beyond noise) | 0.736 | 73 | 31.2% (-0.2) | 70.0% (+2.2) | 8.316% | 1,105.8 MB | 6.3 min | `20261215T072432Z-last-layers-55138432` |
| qlora | supervised | qlora | 44.4% (±3.1) | +43.1 (beyond noise) | 0.469 | 281 | 30.6% (-0.8) | 67.4% (-0.4) | 1.416% | 15.2 MB | 3.1 min | `20261215T073433Z-qlora-282fedd0` |
| dora | supervised | dora | 66.3% (±2.9) | +65.0 (beyond noise) | 0.672 | 72 | 32.2% (+0.8) | 68.6% (+0.8) | 1.442% | 49.1 MB | 8.1 min | `20261215T074034Z-dora-0c040b31` |
| ia3 | supervised | ia3 | 15.5% (±2.2) | +14.2 (beyond noise) | 0.199 | 754 | 31.6% (+0.2) | 69.8% (+2.0) | 0.017% | 33.6 MB | 6.1 min | `20261215T075526Z-ia3-b9059c40` |

Accuracy on 1,000 official Banking77 test messages; band = 1.96 x sqrt(p(1-p)/n). A gain is "beyond noise" when it exceeds the combined band of both runs. HellaSwag and PIQA: 500 fixed questions each; the change is in points against zero-shot (untrained).
