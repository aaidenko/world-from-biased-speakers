240 speakers, up to 600 sentences each. Condition: `per_speaker`, 1 seed(s), 20000 pretraining steps. Cells: median error vs true distance / share of answers within 15% of truth.

**stated pairs** (n≈2000)

| Method | Median error | Within 15% |
|---|---|---|
| LM (final) | 38.2% | 21% |
| LM (best) | 36.4% | 19% |
| LM, scrambled control (final) | 47.7% | 17% |
| LM, scrambled control (best) | 66.0% | 8% |
| majority claim | 34.2% | 5% |
| corrected map | 3.1% | 99% |
| joint solver | 1.9% | 100% |

**majority traps** (n≈2000)

| Method | Median error | Within 15% |
|---|---|---|
| LM (final) | 38.1% | 21% |
| LM (best) | 37.2% | 18% |
| LM, scrambled control (final) | 49.6% | 17% |
| LM, scrambled control (best) | 71.5% | 7% |
| majority claim | 34.9% | 0% |
| corrected map | 3.3% | 99% |
| joint solver | 1.9% | 100% |

**unstated pairs (<=100 km)** (n≈717)

| Method | Median error | Within 15% |
|---|---|---|
| LM (final) | 18.6% | 41% |
| LM (best) | 19.5% | 41% |
| LM, scrambled control (final) | 25.0% | 28% |
| LM, scrambled control (best) | 9.7% | 76% |
| corrected map | 2.9% | 100% |
| joint solver | 1.9% | 100% |

Held-out sentences in speakers' own voices (median error vs what the speaker actually said; their own noise alone gives about 3-4%):
- LM (final): 5.4%
- LM (best): 6.6%
- LM, scrambled control (final): 46.2%
- LM, scrambled control (best): 68.5%
