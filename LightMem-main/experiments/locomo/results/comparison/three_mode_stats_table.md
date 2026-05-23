# Three-Mode Statistics Table

| Mode | Sample Files | Questions | Scored | Accuracy | Avg Judge Score | Input Tokens | Output Tokens | Total Tokens |
|---|---|---|---|---|---|---|---|---|
| Raw Context | 5 | 762 | 697 | 63.41% | 0.6341 | 16,454,306 | 120,602 | 16,574,908 |
| Online-Only Memory | 5 | 762 | 760 | 67.11% | 0.6711 | 1,693,290 | 207,661 | 1,900,951 |
| Offline-Updated Memory | 5 | 762 | 761 | 67.41% | 0.6741 | 1,693,290 + 1,701,114 = 3,394,404 | 207,661 + 204,510 = 412,171 | 1,900,951 + 1,905,624 = 3,806,575 |

## Notes
- This table is computed directly from sample_*.json files; summary.json is not required.
- Accuracy counts judge scores of 1.0 as correct. Partially-correct scores contribute to Avg Judge Score but not binary Accuracy.
- For Offline-Updated Memory, token usage is displayed as Online-Only tokens + Offline-Updated evaluation tokens = combined total, as requested.
- The combined offline token expression does not include memory-construction tokens unless those tokens are present inside the sample_*.json files.
