# C ablation results

C generated recent and beacon_always; beacon_validated is the pinned B reference. All rows 0–29 remain in the denominator.

|Method|Correct / 30|Acceptance|Skipped|Next-query MSE before (question mean)|After (question mean)|
|---|---:|---:|---:|---:|---:|
|beacon_validated|22/30|389157/473472|0|0.000117008|0.000110891|
|recent|22/30|411565/436320|0|0.0001289|0.000119339|
|beacon_always|21/30|458208/458208|0|0.000164249|0.000175543|

Paired differences are method minus beacon_validated. Intervals are question-level percentile bootstrap intervals (10,000 resamples, seed 671), not evidence of equivalence.

- recent_minus_beacon_validated: {"accuracy_delta": {"n": 30, "mean": 0.0, "ci95": [0.0, 0.0], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_error_delta": {"n": 30, "mean": 8.448389794704656e-06, "ci95": [-1.4785591773593092e-05, 3.424103655488701e-05], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_compensation_gain_delta": {"n": 30, "mean": -3.443561981958492e-06, "ci95": [-5.546485799802662e-06, -1.1929034186343861e-06], "bootstrap_seed": 671, "bootstrap_replicates": 10000}}
- beacon_always_minus_beacon_validated: {"accuracy_delta": {"n": 30, "mean": -0.03333333333333333, "ci95": [-0.16666666666666666, 0.06666666666666667], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_error_delta": {"n": 30, "mean": 6.465175312980605e-05, "ci95": [1.3166300968221617e-05, 0.0001333695046850279], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_compensation_gain_delta": {"n": 30, "mean": 1.7410567623155528e-05, "ci95": [1.2313604273496335e-05, 2.2940543736547033e-05], "bootstrap_seed": 671, "bootstrap_replicates": 10000}}

## Limits

- Thirty development questions, one seed; exploratory descriptive comparison.
- B diagnostics come from its published per-question summary; omitted raw traces were not independently verified.
- Generation trajectories differ by method; events and query states are not paired across natural runs.
- Hardware differs between C and B; runtime is not a controlled method-speed comparison, and sampled trajectories can differ across hardware.
- Validation MSE is used to select updates; next-real-query MSE is the independent diagnostic.
- Review cases remain pending for the grading owner; no manual labels were created by C.
