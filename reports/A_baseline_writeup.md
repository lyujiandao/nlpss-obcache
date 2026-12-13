# Baselines: Full KV Cache vs. OBCache Eviction on MATH-500 (draft)

*Draft for the final report, written by A (model, baselines, interface); first written 2026-12-07, extended 2026-12-09 and 2026-12-13 (Section 6). Every number below comes from committed records on `main` / `emily/a-baselines`; the Chinese handoff document `reports/A_baseline_接口说明.md` lists the sources. Sections 1–4 cover the three baselines on the 30-problem development set (rows 0–29). Section 2.1 extends Full and OBCache 1024→768 to rows 0–99. Every result uses one seed rule and is exploratory.*

## 1. Experimental setup

**Model.** Qwen3-4B (Hugging Face `Qwen/Qwen3-4B`, snapshot `1cfa9a7208912126459214e8b04321603b3df60c`), FP16 weights, eager attention, batch size 1, token-by-token decoding with a `DynamicCache`. Thinking mode is enabled through the chat template.

**Data.** MATH-500 (`HuggingFaceH4/MATH-500`, revision `6e4ed1a2`, local `test.jsonl` with sha256 `35dc4108…`). The development set is rows 0–29 in the original file order: 7 Algebra, 6 Precalculus, 6 Intermediate Algebra, 4 Number Theory, 3 Prealgebra, 2 Geometry and 2 Counting & Probability problems. By difficulty there are 3 Level 1, 7 Level 2, 8 Level 3, 2 Level 4 and 10 Level 5 problems. Problems were selected by row index only. We did not filter on answers or model behaviour. Prompts are 42–369 tokens long (mean 115).

**Prompt.** Each problem is wrapped in a single user turn:

> Solve the following mathematics problem. Show your reasoning and put your final answer in \boxed{...}.
>
> {problem}

**Decoding.** We sample with the settings Qwen recommends for thinking mode: temperature 0.6, top-p 0.95, top-k 20, min-p 0. Each problem uses its own generator seed, 42 + row index. The seed is the same for every method, so all methods start from the same random stream. Their outputs still diverge as soon as the caches differ. The generation limit is `max_new_tokens = 16384`.

**Grading.** Only the text after `</think>` is graded. If the thinking block is still open when generation stops, the output has no final answer. The grader extracts `\boxed{}` answers with balanced-brace matching and checks equivalence with Math-Verify (v0.9.0). Some outputs are not given a verdict and are flagged for manual review: those with no answer, a truncated output, an unclosed `\boxed`, several distinct final answers, or a parse failure. We report **accuracy within budget**, which is correct answers divided by all 30 problems. Every other outcome counts as a failure. Outcome categories are kept separate: wrong answer, truncated without answer, finished without answer, and pending review.

**Methods.**
- **Full** keeps the whole KV cache, so nothing is evicted.
- **OBCache** evicts KV entries. The prompt KV is always kept in full; only the generated KV has a budget. When a layer holds `decode_max` generated entries, it is cut back to `decode_min`.
  - Of the `decode_min` entries kept, the 16 most recent positions are always protected. The rest are the highest-scoring generated positions under OBCache-K, with scores computed from the 16 most recent queries.
  - Retained positions may differ across KV heads. The per-layer cache never exceeds `prompt + decode_max − 1` entries after a decoding step.
  - We evaluate two fixed budgets: **512→384** and **1024→768** generated tokens. Both keep the 0.75 ratio of the original 128→96 code. The values were not tuned.

**Integrity checks.** Every record stores a `cache_check_passed` flag, and the flag is true for all 90 records in the table below.
- For Full, the check requires every layer's cache length to equal prompt length plus the number of generated tokens fed back, and no evictions.
- For OBCache, it requires:
  - the per-layer cache bound;
  - the number of eviction rounds to equal the value the budget implies;
  - `prompt + decode_min` entries after every eviction.
- Under truncation, the runs evicted 124 rounds at 512→384 and 60 rounds at 1024→768.

**Code and hardware.** All baseline runs used identical code: press `281249ba…`, grader `b6f706dc…`, runner `64e5e33f…`; the runner is the version committed in `bbc2e5d`. Software was torch 2.11.0+cu128 and transformers 5.3.0. All runs were on one NVIDIA A100-SXM4-80GB MIG `3g.40gb` slice on the same cluster node.

**Provenance.** The Full and OBCache 512→384 columns each combine two runs on disjoint rows with identical settings. One run covers a 10-row diagnostic subset (rows 1, 9, 11, 12, 15, 22, 23, 24, 25, 26) and the other covers the remaining 20 rows. The OBCache 1024→768 column is a single 30-row run. Together the two parts cover rows 0–29 exactly once.

## 2. Results

**Table 1.** Qwen3-4B on MATH-500 rows 0–29, sampled decoding, one seed per problem (42 + row), 16384-token limit.

| Method | Correct | Wrong answer | Truncated, no answer | Pending review | Accuracy within budget | Problems with eviction | Mean generated tokens | Median generated tokens |
|---|---|---|---|---|---|---|---|---|
| Full | 24 | 1 | 4 | 1 | 0.800 | 0/30 | 5223 | 3544 |
| OBCache 512→384 | 21 | 0 | 9 | 0 | 0.700 | 30/30 | 7433 | 4234 |
| OBCache 1024→768 | 24 | 0 | 6 | 0 | 0.800 | 30/30 | 6141 | 3822 |

95% Wilson intervals:
- 24/30: [0.63, 0.91]
- 21/30: [0.52, 0.83]

**Full's pending record.** One Full output (row 25) is still pending review. It gives two boxed values, `\boxed{-2}, \boxed{1}`, for a problem whose reference answer is `1,-2`, and the grader flags it as "multiple distinct final answers". It is counted as not correct until D, who owns grading, decides it. If D accepts it, Full has 25/30 (0.833).

**Eviction coverage.** Both budgets triggered eviction on every problem, so restricting the analysis to problems with eviction gives the same numbers as the full table.

### 2.1 Extension to 100 problems: Full vs. OBCache 1024→768

We extended two of the baselines, Full and OBCache 1024→768, to MATH-500 rows 30–99 with identical code and settings. Rows 30–99 were fixed by index before any result on them was seen and were not used for any design decision, unlike the development rows 0–29. The 100 rows contain 11 Level 1, 25 Level 2, 19 Level 3, 22 Level 4 and 23 Level 5 problems. OBCache 512→384 has not been run on rows 30–99 by A (rows 30–59 are being run by another group member), so it is absent from this table. All 200 records pass the cache checks.

**Table 1b.** Qwen3-4B on MATH-500 rows 0–99, sampled decoding, one seed per problem (42 + row), 16384-token limit.

| Method | Correct | Wrong answer | Truncated, no answer | Pending review | Accuracy within budget (95% Wilson) | Mean generated tokens |
|---|---|---|---|---|---|---|
| Full | 89 | 1 | 6 | 4 | 0.890 [0.81, 0.94] | 4460 |
| OBCache 1024→768 | 84 | 1 | 15 | 0 | 0.840 [0.76, 0.90] | 5434 |

- **Pending records.** Four Full outputs (rows 25, 36, 80, 94) give several distinct boxed answers and are pending D's review; they count as not correct. On rows 25, 36 and 80 one of the candidates matches the reference answer; on row 94 none does. If D accepted the first three, Full would have 92/100.
- **Per-problem differences.** Full is correct and OBCache 1024→768 is not on 7 problems (rows 17, 21, 43, 60, 71, 82, 88). The reverse holds on 2 problems (rows 7 and 25, where Full is truncated or pending). Counting pending records as not correct, the exact sign test on these 9 discordant problems gives p = 0.18. The direction favours Full, but 100 problems with one seed do not establish a difference.
- **Failure modes.** 15 of the 16 OBCache 1024→768 failures are truncations without a final answer. One (row 60) is a wrong final answer, `(6, 31, 1)` against the reference `(6,31,-1)`. The observation on rows 0–29 that eviction failures were all truncations therefore does not hold on 100 problems.
- **Length.** On the 82 problems both methods solve, mean generated length is 2964 tokens for Full and 3324 for 1024→768. 1024→768 is longer on 43 of them, with a median length ratio of 1.01.
- **Time and memory**, with the same scope as Section 4: total time 300.8 min (Full) and 498.8 min (1024→768); peak allocated memory 10276 MiB and 7939 MiB.

## 3. Per-problem analysis (rows 0–29)

All three methods are correct on 20 of the 30 problems. Table 2 lists the other 10.

**Table 2.** Problems on which at least one method did not answer correctly. Numbers are generated tokens; "trunc." means the run hit the 16384-token limit with no final answer.

| Row | Problem | Full | OBCache 512→384 | OBCache 1024→768 |
|---|---|---|---|---|
| 7 | precalculus/927 | trunc. | correct (5828) | correct (5508) |
| 9 | prealgebra/1139 | trunc. | trunc. | trunc. |
| 10 | number_theory/1032 | correct (6610) | trunc. | correct (7444) |
| 11 | intermediate_algebra/1197 | wrong (7320) | trunc. | trunc. |
| 15 | precalculus/990 | correct (4122) | trunc. | correct (4764) |
| 17 | precalculus/1199 | correct (5524) | trunc. | trunc. |
| 18 | geometry/434 | trunc. | trunc. | trunc. |
| 21 | intermediate_algebra/607 | correct (4797) | trunc. | trunc. |
| 25 | intermediate_algebra/1388 | pending review (6077) | trunc. | correct (7983) |
| 26 | counting_and_probability/525 | trunc. | trunc. | trunc. |

**Gains and losses relative to Full.** We compare each budget with Full on the same problem with the same seed.

- **OBCache 512→384**
  - Fails on 4 problems that Full solves: rows 10, 15, 17 and 21, all truncated.
  - Solves 1 problem on which Full truncated: row 7.
  - Row 25 is pending for Full and truncated for 512→384.
  - On the 5 decided discordant problems the split is 4 to 1 (exact sign test, two-sided p = 0.375).
- **OBCache 1024→768**
  - Fails on 2 problems that Full solves: rows 17 and 21, both truncated.
  - Solves row 7, which Full truncated, and row 25, which is pending for Full.
- **Equal counts do not mean equal behaviour.** 1024→768 and Full both have 24 confirmed correct answers, but they fail on different problems. Full's count does not yet include the pending row 25. With 30 problems and one seed, the matching totals do **not** show that 1024→768 is lossless. A discordance of 2 against 2 problems cannot tell "no effect" from a small effect.
- **Sampling variability.** Full truncated on row 7 under sampling, although it solved the same problem in 3651 tokens under greedy decoding in an earlier diagnostic run. This suggests that single-seed variation alone can flip a problem's outcome. A one-problem difference between methods is therefore weak evidence.

**Failure modes.** The only wrong final answer in the table is Full on row 11. Every OBCache failure, under both budgets, is a run that reached 16384 tokens without closing its reasoning or giving a boxed answer. Under our metric, eviction shows up as **non-termination within the budget**, not as confidently wrong answers. With 15 OBCache failures in total, this does not establish that eviction never causes wrong answers. Three problems (rows 9, 18 and 26) are truncated by all three methods, so a larger generation limit might change those results for every method.

**Generation length.**
- **All 30 problems.** Mean generated length rises from 5223 tokens (Full) to 6141 (1024→768) and 7433 (512→384). Most of this difference comes from the extra truncated runs, which each count as 16384 tokens.
- **The 20 problems all three methods solve.**
  - Mean length: 2836 (Full), 3011 (1024→768), 3485 (512→384).
  - 512→384 is longer than Full on 13 of the 20 (median ratio 1.11).
  - 1024→768 is longer than Full on 11 of the 20 (median ratio 1.01).
  - Per-problem length ratios range from 0.57 to 2.35.
  - With one sample per problem, these length differences may come partly from sampling noise rather than from eviction.

**Interpretation.**
- **The tighter budget goes with longer generations and more truncation.** That pattern is consistent with the hypothesis that eviction removes intermediate reasoning the model later needs, which then makes it re-derive steps or fail to converge.
- **This is not a demonstrated cause.** We have not measured what information was evicted, nor shown that "forgetting" causes the extra length. Testing this would need, for example, analysis of evicted positions or controlled restoration experiments.
- **Compensation results are not part of this section.** The compensation methods (value refitting with held-out validation) are evaluated separately. Nothing here shows that compensation helps.

## 4. Time and memory: what the numbers measure

| Method | Total time, 30 problems (min) | Generated tokens per second (overall) | Peak allocated GPU memory (MiB) |
|---|---|---|---|
| Full | 111.7 | 23.4 | 10276 |
| OBCache 512→384 | 208.1 | 17.9 | 7856 |
| OBCache 1024→768 | 167.2 | 18.4 | 7938 |

**What the time measures.**
- The timer runs from the start of prefill to the end of the decoding loop (with CUDA synchronization) and sums over the problems.
- It excludes model loading, prompt tokenization, detokenization and grading.
- Decoding is a Python loop that calls the model once per token with eager attention.
- The OBCache times also include work that an optimized implementation would not do:
  - a per-layer forward hook that recomputes pre-RoPE queries at every step;
  - maintenance of the beacon query pool, which OBCache itself does not use;
  - copying the retained indices to the CPU to hash them at every eviction.
- Shadow caches for the compensation diagnostics are not created for these baselines.
- These numbers therefore describe this research implementation. They are **not** evidence that eviction is slower or faster in deployment. Total time also depends on how many tokens each method generates.

**What the memory measures.**
- Memory is `torch.cuda.max_memory_allocated`, reset before each problem. We report the maximum over the 30 problems.
- It includes the model weights (about 7.5 GiB) and all temporary tensors.
- Full reaches its peak on the problems that use the whole 16384-token limit. The OBCache peaks stay near the weight footprint because the generated KV is bounded.
- `max_memory_reserved` is also recorded. It is not reset between problems that run in the same process, so we do not use it for comparison.
- None of these figures is the minimum memory a deployment would need.

## 5. Limitations

- **Sample size and selection.** The three-baseline comparison uses only 30 problems, and they are the development set used for debugging and design decisions. The 100-problem extension covers only Full and OBCache 1024→768. The diagnostic subset was chosen after inspecting greedy results, although every reported number here covers all 30 rows. Confidence intervals are wide: [0.52, 0.83] for 21/30. None of the differences between methods is statistically significant.
- **Randomness.** There is one sampled trajectory per problem and method, with seed 42 + row. We have not measured run-to-run variance, and we have not checked that sampled GPU runs reproduce bit for bit. Greedy GPU runs did reproduce exactly in our regression check.
- **Generation limit.** The 16384-token cap turns long but possibly eventually correct runs into failures. Results under a different limit could differ, especially for the problems all methods truncate.
- **Budgets.** The two budgets are fixed token counts, chosen for convenience and not tuned. The final budget for the report is still to be agreed by the group.
- **Scope of the implementation.** It supports batch size 1, Qwen3-style models, `DynamicCache` and token-by-token decoding only. It has been tested on one model and one benchmark.
- **Pending review.** Full's row 25 is pending review by D. Until D decides, it counts as not correct, and Full's count on rows 0–29 may change from 24 to 25. On rows 0–99, four Full records (rows 25, 36, 80, 94) are pending.

## 6. Information loss and cost: next-token KL under teacher forcing

*Added 2026-12-13 in response to the proposal feedback, which asked for (i) an estimate of the information lost by eviction, for which a loss-based estimate is acceptable, and (ii) the cost of the method compared with eviction alone. The measurement is complete for 35 of 100 problems; the numbers in 6.3 are **interim** and will be replaced by the 100-problem results.*

### 6.1 Method

**Why a new measurement.** Accuracy within budget is a coarse, single-seed outcome: on 100 problems the paired accuracy differences between compensation and OBCache have intervals that include zero at both budgets. B's attention-output MSE is local: it says whether compensation restores one layer's attention output, not whether the model's prediction is restored. We therefore measure the effect of eviction on the model's **output distribution**.

**Teacher forcing on Full's own trajectory.** For each problem we take the text Full generated in its sampled run (seed 42 + row), re-tokenize it, and feed it one token at a time to Full and to each compressed variant. Each variant has its own cache and its own `BeaconOBCachePress`, so eviction and compensation run through exactly the code used for generation. All variants therefore condition on the **same token prefix**, nothing is sampled, and the measurement is deterministic.

**Metrics.** At every decoding step we compare full-vocabulary next-token distributions, that is, the softmax of the raw logits at T = 1, before top-k / top-p / min-p filtering:
- **KL(P_Full ‖ P_method)** (primary, fixed before the full run). It is the expected extra log-loss, in nats per token, of predicting Full's next token from the compressed cache instead of the full cache. It is the information about the next token that the compressed cache no longer supplies, measured against the model's own full-cache prediction.
- **NLL increase** (secondary). The negative log-likelihood of the token Full actually generated, under the method, minus the same quantity under Full. This is the "loss increase" estimate the feedback mentions. It uses one sampled token per step, so it is noisier than KL.
- **Top-1 agreement** with Full's most likely next token.

**Window and averaging.** A variant's cache equals Full's cache until its first eviction, which happens after step `decode_max`. We evaluate the 2048 steps after that point, which covers 16 eviction rounds at 512→384 and 8 at 1024→768. Each problem is replayed for at most 3072 steps, and shorter problems contribute the steps they have. Every statistic is averaged within a problem first, then across problems. Paired differences between methods use a bootstrap over problems (10,000 resamples).

**Checks, per problem.**
- **The replayed tokens are the generated tokens.** During the Full pass the original sampler is re-run with the original seed at every step. On the original hardware every re-sampled token must equal the re-tokenized reference token. On the 35 problems so far, all 3073 checked tokens per problem match, so the replay is equivalent to a full re-run and re-tokenization introduced no error. A group member who replayed one problem on different hardware found 3 of 3073 tokens differ, starting at step 567, which is expected from floating-point differences between GPUs. The fed tokens are still the reference tokens, so KL remains well defined. Only timings from different hardware are not comparable.
- **KL is exactly zero before the first eviction** for every variant.
- **Eviction rounds and cache lengths** pass the same checks as the generation runs.

**Variants.** Full, `obcache` and `beacon_validated` (B's compensation with held-out validation; team settings: 16 beacon + 16 recent queries, ridge 0.01, at most 8 values updated per KV head), each at 512→384 and 1024→768.

### 6.2 What the timing measures

Each forward pass, including the press hook (scoring, eviction, value fitting), is timed separately with CUDA synchronization. All variants process **the same tokens**, so differences in time per step are the overhead of the method itself and are not caused by different output lengths, unlike the end-to-end times in Section 4. Shadow-cache diagnostics are off, since they never change the cache. The same implementation caveats as Section 4 apply: OBCache's cost over Full here comes from the unoptimized Python hook (query recomputation, beacon-pool maintenance, hashing), not from eviction as such. Memory cannot be separated per method in this replay, because all five caches share one process. Per-method memory comes from the end-to-end runs: Section 4 for OBCache, and B's report gives +296 MiB peak allocated for compensation over OBCache on the same GPU.

### 6.3 Interim results (35 of 100 problems: rows 33, 67, 89 and the 32-row share `part1`)

**Table 3 (interim).** Window means over problems, with 95% bootstrap intervals over problems.

| Variant | KL (nats/token) | NLL increase | Top-1 agreement | ms per step |
|---|---|---|---|---|
| Full | 0 | 0 | 1 | 35.2 |
| OBCache 512→384 | 0.091 [0.077, 0.106] | 0.092 [0.077, 0.108] | 0.944 | 56.8 |
| + compensation 512→384 | 0.092 [0.078, 0.107] | 0.091 [0.076, 0.107] | 0.944 | 59.1 |
| OBCache 1024→768 | 0.032 [0.024, 0.041] | 0.032 [0.023, 0.041] | 0.968 | 56.6 |
| + compensation 1024→768 | 0.032 [0.024, 0.042] | 0.030 [0.022, 0.040] | 0.969 | 57.6 |

Interim observations, to be checked on 100 problems:
- **Information loss accumulates.** On the problems long enough to cover every round (21 at 512→384, 19 at 1024→768), OBCache's mean KL rises from about 0.008 nats in the first eviction round to about 0.17 at 512→384 and 0.06–0.08 at 1024→768. The larger budget loses roughly a third as much.
- **Compensation does not move the output distribution closer to Full.**
  - At 512→384, KL is slightly *higher* with compensation: +0.0014 nats (+1.5%), 95% interval [+0.0006, +0.0022], higher on 27 of 35 problems.
  - At 1024→768 the difference is +0.0001 [−0.0003, +0.0006].
  - The NLL of Full's actual tokens moves slightly the other way: −0.0007 [−0.0017, +0.0003] at 512→384 and −0.0012 [−0.0018, −0.0007] at 1024→768.
  - All these changes are below 4% of the loss caused by eviction itself (0.3–3.9% of the corresponding OBCache value).
  - This matches B's end-to-end picture: local attention MSE falls by 1–4%, while accuracy and the model's predictions barely change.
- **Cost.** Compensation adds 2.3 ms per step (+4%) over OBCache at 512→384 and 1.0 ms (+2%) at 1024→768. That is a small cost for a small, mixed effect.
- **KL vs end-to-end outcome.**
  - The problems a method failed in its own run do *not* have higher KL on Full's trajectory: AUC 0.35–0.39, with intervals that include 0.5 and only 5–6 failures per variant.
  - KL and outcome come from different trajectories, and both depend on problem difficulty and length, so we do not interpret this association yet.

**Reproducing.** Scripts: `scripts/run_kl_replay.py` (replay), `scripts/merge_kl_replay.py` (checks and merging of row shares), `scripts/analyze_kl_replay.py` (figures and tables). Commands are in Section 5.6 of the handoff document. Raw shares: `results/q4b_kl_replay_pilot/` and `results/q4b_kl_replay_part1/`.
