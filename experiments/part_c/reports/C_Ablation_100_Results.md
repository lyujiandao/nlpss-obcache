# C ablations: 100 questions

C30 is reused unchanged; only rows 30-99 were generated in this extension. B100 is the pinned published reference.

## all100

| Method | Correct / n | Accuracy | Accepted / fitted | Next MSE before | Next MSE after |
|---|---:|---:|---:|---:|---:|
| recent | 77 / 100 | 77.00% | 1221580 / 1295136 | 0.00012598432 | 0.00011695378 |
| beacon_always | 72 / 100 | 72.00% | 1382688 / 1382688 | 0.00013549083 | 0.00014541969 |
| beacon_validated | 77 / 100 | 77.00% | 1094840 / 1333728 | 0.00012293267 | 0.00011768881 |

Question-level paired bootstrap: 10,000 resamples, seed 671.
- recent_minus_beacon_validated: {"accuracy_delta": {"n": 100, "mean": 0.0, "ci95": [-0.03, 0.03], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_error_delta": {"n": 100, "mean": -7.350221727310959e-07, "ci95": [-2.0897201328546323e-05, 1.6897419194813397e-05], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_compensation_gain_delta": {"n": 100, "mean": -3.78666911472131e-06, "ci95": [-6.3531040677245145e-06, -1.2304927651960473e-06], "bootstrap_seed": 671, "bootstrap_replicates": 10000}}
- beacon_always_minus_beacon_validated: {"accuracy_delta": {"n": 100, "mean": -0.05, "ci95": [-0.11, 0.0], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_error_delta": {"n": 100, "mean": 2.7730880475594134e-05, "ci95": [-1.8679811985514216e-07, 5.765171014504401e-05], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_compensation_gain_delta": {"n": 100, "mean": 1.517272073088041e-05, "ci95": [1.1704249398510776e-05, 1.861673498352112e-05], "bootstrap_seed": 671, "bootstrap_replicates": 10000}}

## original30

| Method | Correct / n | Accuracy | Accepted / fitted | Next MSE before | Next MSE after |
|---|---:|---:|---:|---:|---:|
| recent | 22 / 30 | 73.33% | 411565 / 436320 | 0.00012889956 | 0.00011933947 |
| beacon_always | 21 / 30 | 70.00% | 458208 / 458208 | 0.00016424879 | 0.00017554283 |
| beacon_validated | 22 / 30 | 73.33% | 389157 / 473472 | 0.00011700761 | 0.00011089108 |

Question-level paired bootstrap: 10,000 resamples, seed 671.
- recent_minus_beacon_validated: {"accuracy_delta": {"n": 30, "mean": 0.0, "ci95": [0.0, 0.0], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_error_delta": {"n": 30, "mean": 8.448389794704656e-06, "ci95": [-1.4785591773593092e-05, 3.424103655488701e-05], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_compensation_gain_delta": {"n": 30, "mean": -3.443561981958492e-06, "ci95": [-5.546485799802662e-06, -1.1929034186343861e-06], "bootstrap_seed": 671, "bootstrap_replicates": 10000}}
- beacon_always_minus_beacon_validated: {"accuracy_delta": {"n": 30, "mean": -0.03333333333333333, "ci95": [-0.16666666666666666, 0.06666666666666667], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_error_delta": {"n": 30, "mean": 6.465175312980605e-05, "ci95": [1.3166300968221617e-05, 0.0001333695046850279], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_compensation_gain_delta": {"n": 30, "mean": 1.7410567623155528e-05, "ci95": [1.2313604273496335e-05, 2.2940543736547033e-05], "bootstrap_seed": 671, "bootstrap_replicates": 10000}}

## new70

| Method | Correct / n | Accuracy | Accepted / fitted | Next MSE before | Next MSE after |
|---|---:|---:|---:|---:|---:|
| recent | 55 / 70 | 78.57% | 810015 / 858816 | 0.00012473493 | 0.00011593135 |
| beacon_always | 51 / 70 | 72.86% | 924480 / 924480 | 0.000123166 | 0.00013250977 |
| beacon_validated | 55 / 70 | 78.57% | 705683 / 860256 | 0.00012547199 | 0.00012060212 |

Question-level paired bootstrap: 10,000 resamples, seed 671.
- recent_minus_beacon_validated: {"accuracy_delta": {"n": 70, "mean": 0.0, "ci95": [-0.04285714285714286, 0.04285714285714286], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_error_delta": {"n": 70, "mean": -4.670770158774988e-06, "ci95": [-3.162541183701248e-05, 1.7703098589801724e-05], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_compensation_gain_delta": {"n": 70, "mean": -3.933715028762518e-06, "ci95": [-7.400474019626981e-06, -4.017616340796393e-07], "bootstrap_seed": 671, "bootstrap_replicates": 10000}}
- beacon_always_minus_beacon_validated: {"accuracy_delta": {"n": 70, "mean": -0.05714285714285714, "ci95": [-0.12857142857142856, 0.0], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_error_delta": {"n": 70, "mean": 1.190764933807474e-05, "ci95": [-2.0529799061751943e-05, 4.220386650583116e-05], "bootstrap_seed": 671, "bootstrap_replicates": 10000}, "next_compensation_gain_delta": {"n": 70, "mean": 1.4213643491333928e-05, "ci95": [9.709414572469539e-06, 1.853941439720125e-05], "bootstrap_seed": 671, "bootstrap_replicates": 10000}}

## Limits

- 100 fixed contiguous questions; one seed per question; original30 and new70 reported separately.
- B per-question summaries are published results; omitted raw B diagnostic traces were not independently verified.
- B and C use different GPUs; do not infer controlled speed differences or exact cross-GPU reproducibility.
- Natural trajectories differ by method; align by question, not by eviction events.
- No grading labels, algorithm parameters, or generation limits changed.
- 100-question summary is only complete after all 200 C records and their cache/diagnostic checks pass.
