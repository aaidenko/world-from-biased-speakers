Run `per_speaker_big`. Held-out-town probe error in km (lower is better). Columns are model layers (0 = token embedding).

**Seed 0.** Predicting the average town position gives 83.6 km. After the best linear transform, the majority map still differs from the true map by 3.6 km, so probes can only tell the two apart below roughly that level.

| Model | Target | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|---|
| control_best | true map | 83.8 | 84.0 | 84.0 | 84.0 | 84.0 |
| control_best | majority map | 83.7 | 83.9 | 83.9 | 83.9 | 83.9 |
| control_final | true map | 83.8 | 83.9 | 84.1 | 84.1 | 84.1 |
| control_final | majority map | 83.7 | 83.8 | 84.0 | 84.1 | 84.0 |
| lm_best | true map | 83.8 | 83.9 | 83.8 | 83.9 | 83.9 |
| lm_best | majority map | 83.7 | 83.8 | 83.7 | 83.8 | 83.8 |
| lm_final | true map | 83.8 | 83.8 | 83.8 | 83.8 | 83.8 |
| lm_final | majority map | 83.7 | 83.7 | 83.7 | 83.7 | 83.7 |
| untrained | true map | 83.8 | 83.8 | 83.8 | 83.8 | 83.8 |
| untrained | majority map | 83.7 | 83.7 | 83.7 | 83.7 | 83.7 |

