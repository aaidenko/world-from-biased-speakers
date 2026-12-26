240 speakers, up to 600 sentences each. Condition: `per_speaker`, 1 seed(s), 20000 pretraining steps. Cells: median error vs true distance / share of answers within 15% of truth.

**stated pairs** (n≈2000)

| Method | Median error | Within 15% |
|---|---|---|
| LM | 26.7% | 26% |
| LM, scrambled control | 67.3% | 10% |
| majority claim | 33.4% | 6% |
| corrected map | 3.7% | 99% |
| joint solver | 2.0% | 100% |

**majority traps** (n≈2000)

| Method | Median error | Within 15% |
|---|---|---|
| LM | 27.8% | 25% |
| LM, scrambled control | 69.6% | 10% |
| majority claim | 34.0% | 0% |
| corrected map | 3.6% | 99% |
| joint solver | 2.0% | 100% |

**unstated pairs (<=100 km)** (n≈750)

| Method | Median error | Within 15% |
|---|---|---|
| LM | 15.4% | 49% |
| LM, scrambled control | 25.3% | 29% |
| corrected map | 2.8% | 100% |
| joint solver | 1.9% | 100% |

Held-out sentences in speakers' own voices (median error vs what the speaker actually said; their own noise alone gives about 3-4%):
- LM: 7.2%
- LM, scrambled control: 50.6%
