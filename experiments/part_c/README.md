# Part C: 30 original + 70 additional questions

This package contains the recent-query and always-accept ablations, their fixed B references and C100 results. It is separate from the later part3 KL replay.

## Scripts

- scripts/run_c_experiments30.py: rows 0-29, two methods, 60 records; smoke mode uses rows 0 and 3.
- scripts/run_c_extension70.py: only rows 30-99, two methods, 140 new records. Its phase argument is extension70.
- scripts/check_c_probes.py: CPU functional checks for probe construction, fit/validation separation and acceptance.
- scripts/analyze_c_results.py: 30-question analysis and shared statistical helpers.
- scripts/analyze_c_100.py: full validation and 100-question analysis against fixed B100.

Renames/relocation change paths, imports and phase labels only. Algorithm, grading, sampling, budgets and statistics remain unchanged. Shared method code stays in the existing repository; it is not duplicated here.

## File purposes

- results/initial_r000-029 and results/extension_r030-099 contain configs, code hashes, question lists and compact summaries.
- analysis_r000-099 contains analysis.json and per_question_c.csv; reports/C_Ablation_100_Results.md is the final report.
- reference_b100 pins B100 to 8a24dd51002b647de296bc07affef3a606c91523; reference_b supplies the original 30-question comparison.
- analysis_r000-029/analysis.json and reports/C_Ablation_Results.md are frozen inputs required by C100 integrity checks.
- provenance contains probe checks, original-result hashes, model identity and an omitted-raw-data manifest.

Historical JSON/report paths and hash keys are preserved as evidence. The scripts resolve relocated files: old main -> results/initial_r000-029; extension100 -> results/extension_r030-099; analysis -> analysis_r000-029; analysis100 -> analysis_r000-099.

## Reproduction

Use the repository's documented dependencies and Qwen/Qwen3-4B revision 1cfa9a7208912126459214e8b04321603b3df60c. Configs record the original environment and parameters. The model directory must be named with that revision. Verify downloaded files against provenance/model_provenance.json, then place that manifest beside the model's config.json; the launchers require it.

From repository root, these commands start new GPU experiments:

    PYTHONPATH=. python experiments/part_c/scripts/run_c_experiments30.py --phase smoke --model /path/to/1cfa9a7208912126459214e8b04321603b3df60c
    PYTHONPATH=. python experiments/part_c/scripts/run_c_experiments30.py --phase main --model /path/to/1cfa9a7208912126459214e8b04321603b3df60c
    PYTHONPATH=. python experiments/part_c/scripts/run_c_extension70.py --phase extension70 --model /path/to/1cfa9a7208912126459214e8b04321603b3df60c

GPU occupancy checks, the lock and resume are retained. Run new generations in a separate checkout. New stochastic results require their own provenance and frozen C30 hashes; do not substitute them into the historical checksum set.

The two large C records.jsonl files are excluded from normal Git and preserved on 5090.lab. provenance/raw_records_manifest.json gives counts, byte sizes, hashes and restore paths. No public download is currently configured. A clean clone can inspect the method and reproduce the settings, but cannot revalidate every original diagnostic event without these archived raw files.

After restoring the original raw files and retaining the frozen C30 analysis/report, run:

    PYTHONPATH=. python experiments/part_c/scripts/analyze_c_100.py

Logs, monitors, PID/status files, locks, model weights, environments, smoke results and screening traces are omitted. B and C used different GPUs; do not interpret their absolute latency as a controlled comparison.
