# KL replay part3

32 unique original rows: 0,2,3,6,10,15,18,22,26,28,31,35,39,41,50,52,55,61,64,71,72,76,79,80,81,84,86,88,93,94,97,98.

This share belongs beside results/q4b_kl_replay_part1 and the planned results/q4b_kl_replay_part2. It used main 140a431fbd99a39f64fdb286016e269013db998d, five same-prefix variants, at most 3072 steps and a 2048-step post-first-eviction window. config.json records all settings.

records.jsonl contains 32 per-question replay summaries. steps/ contains 32 NPZ files needed to recompute KL, delta-NLL, Top1 agreement, window metrics and plots. These compact files are necessary result data. summary.json and analysis/ contain numerical results, the report, four plots and the controlled same-question comparison.

The existing scripts/run_kl_replay.py and scripts/analyze_kl_replay.py are reused without modification. Follow the repository analysis documentation and the saved configuration. Reanalysis of stored NPZ data needs no GPU; new replay requires the model and reference inputs specified in config.json.

provenance/validation.json records row/NPZ/cache/pre-eviction and source-integrity checks. provenance/runner_compatibility.json records AST equivalence of PROMPT_TEMPLATE, git_commit, next_token and expected_rounds with part1. The actual runner hash 889dbe3cdc95e1defdaaabca77eb06c9d0fb9a6aa14771df31e462bcda63b6bb is retained.

Integration limitation: existing main's merge_kl_replay.py whitelist does not yet include this runner hash. This upload only adds files and does not modify that script or historical hashes. The maintainer must separately review the compatibility evidence and update the whitelist before using that merger with part3. No 100-question merged result is claimed here.

Reference resampling is exact only for row 86 (1/32). Row 94 retokenizes to 13909 tokens versus the recorded 13928 including EOS; decoded text round-trips consistently. No row is dropped. Replay fidelity metrics are not regenerated-answer accuracy.

Latency is from the RTX 5090. Compare compensation against no compensation at the same budget, question and hardware; do not pool A100/5090 absolute latency. The existing analyzer's window section uses the overall variant ms/step field. Use controlled_comparison.json for the matched-window comparison and keep that distinction when reporting.
