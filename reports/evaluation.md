# SilentBreak evaluation

Seeds: 1, 2, 3 (thresholds were tuned on seed 42). Fault rate 25%.
Faults per seed: about 123. Values are mean ± std across seeds.

## Overall

| System | Recall | Precision | F1 | False alarms per 100 clean batches | Right column named |
| --- | --- | --- | --- | --- | --- |
| SilentBreak | 94.2% ± 3.6% | 91.2% ± 1.2% | 92.7% ± 2.3% | 2.6 ± 0.2 | 100.0% ± 0.0% |
| Baseline | 54.5% ± 2.2% | 62.0% ± 2.9% | 58.0% ± 2.5% | 9.7 ± 1.6 | n/a |

## Recall by fault type

| Fault type | SilentBreak | Baseline |
| --- | --- | --- |
| category_drift | 97% | 8% |
| drop_column | 100% | 100% |
| duplicate_rows | 60% | 7% |
| null_spike | 91% | 100% |
| partial_batch | 100% | 96% |
| rename_column | 100% | 100% |
| type_change | 100% | 10% |
| unit_change | 100% | 6% |
