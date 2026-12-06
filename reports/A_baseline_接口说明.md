# A 负责部分：baseline 运行与 B/C 接口说明

本文按当前代码（`kvpress/presses/beacon_obcache_press.py`、`scripts/run_beacon_math500.py`）整理，行号以本次提交为准。

## 1. 生成流程与预算口径

`scripts/run_beacon_math500.py` 对每道题、每种方法新建一个 `BeaconOBCachePress`，在 `with press(model):` 内先做一次完整 prefill，然后逐 token greedy decode，每步显式传入 `position_ids` 并设置 `press.position`。

- **Full**：`method="full"` 时不注册任何 hook（第 274–276 行），因此不会发生删除。runner 会检查每层 cache 长度是否等于 `prompt_tokens + generated_tokens - 1`，并要求 `events` 为空。
- **OBCache 及补偿方法**：题目（prompt）KV 全部保留，只对**生成部分的 KV** 设预算。某层生成 KV 达到 `decode_max` 时，删到 `decode_min`；其中包含强制保留的最近 16 个位置。因此每步结束后，每层 cache 不超过 `prompt_tokens + decode_max - 1`。runner 还会检查删除轮数是否等于 `1 + (fed - decode_max) // (decode_max - decode_min)`，结果记录在 `cache_check_passed`。
- 预算按**固定 token 数**计算，不按比例计算。报告里的保留率应写成“生成 KV 最多保留 decode_max−1 个”，不要写成“总 KV 的 x%”。

## 2. B/C 需要的接入点

所有逻辑都在同一个 forward hook `_hook`（第 195 行）中。hook 挂在每层 `self_attn` 上，在该层 attention 计算之后执行。

| 步骤 | 位置 | 说明 |
|---|---|---|
| 取当前 K、V | 第 204 行 `keys,values = entry.keys,entry.values` | `entry = cache.layers[layer]`，形状为 `[1, kv_heads, T, head_dim]`。这里已经包含当前 token 的 KV，K 已经做过 RoPE |
| 取 query | 第 207 行 `get_prerope_query_states(module, hidden)` | 返回 pre-RoPE query，形状为 `[1, q_heads, t, head_dim]`。prefill 时 `t` 等于题目长度，decode 时 `t=1` |
| 维护 probe 池 | 第 225 行 `bank.update(pre,pos)` → `BeaconQueryBank` | C 的历史/近期 probe 都在这里维护。`observation()`（第 65 行）返回经过 RoPE 的 probe、对齐后的位置和来源 token 位置 |
| 触发删除 | 第 226 行 | 生成 KV 少于 `decode_max` 时直接返回 |
| OBCache 打分与保留位置 | 第 234 行 `score_from_attention`；第 238–241 行 `topk` → `indices` | `indices` 的形状为 `[1, kv_heads, prompt+decode_min]`，表示保留的物理下标：题目全部保留，再加上按打分选出的中间部分和最近窗口。每个 KV head 可以保留不同位置 |
| 仅删除（obcache） | 第 243 行分支 | 直接 gather，不做补偿 |
| 补偿用的 probe | 第 250–254 行 | `recent` 使用近期 query；`beacon_*` 使用 `bank.observation()`，也就是历史 beacon 加近期 query |
| 拟合与验证 | `fit_values`（第 105 行） | 按来源 token 位置的奇偶，把 probe 分成拟合组和验证组；每个 KV head 求解一次 ridge 最小二乘 |
| 接受或回退 | 第 142 行判断，第 144 行写入候选值 | `beacon_validated`/`recent` 要求验证误差严格下降，否则保留原 value，也就是直接删除的结果；`beacon_always` 不验证 |
| 写回 cache | 第 263–264 行 `entry.keys,entry.values = ck,cv`，更新 `key_positions` | 写回后，下一步 decode 使用压缩后的 cache。绝对位置保存在 `press.key_positions`，不使用物理下标 |
| 诊断 | `_future`（第 183 行）、`press.events`、`press.future_errors` | 每次层级删除都会记录 `index_sha256`、接受情况、验证误差，以及删除后下一个真实 query 上的误差 |

**现状**：上述流程在当前代码里已经全部接好，5 种方法可以用 `--methods` 切换。B 修改补偿算法时，只需要改 `fit_values`；C 修改 probe 选择或验证规则时，主要修改 `BeaconQueryBank` 和 `fit_values` 中的 `role` 与 `accepted` 判断。不需要再改模型或 runner。

## 3. 当前限制（A 侧）

- 只支持 batch=1、Qwen3 风格模型、`DynamicCache`、逐 token decode、eager attention。
- `obcache` 方法也会维护 beacon 池，这部分属于不必要的开销。因此，不能直接用它的耗时代表“纯 OBCache”。
- 当前只记录 `torch.cuda.max_memory_allocated`。这个值包含模型权重和诊断用 shadow cache，不等于部署时的最小显存。

## 4. 已验证的 baseline 运行（2026-12-05）

本次是工程 smoke test，只跑了 3 题，不能说明方法优劣。配置如下：Qwen3-4B（snapshot `1cfa9a72`）、FP16、eager attention、greedy 解码、开启 thinking、`max_new_tokens=16384`，生成 KV 预算为 1024→768，题目 KV 全部保留。运行环境是 Skipjack 的 A100 MIG 3g.40gb，job 2558610。结果保存在 `results/qwen3_4b_baseline_smoke_t3_n16384/`。

| 题目 | 方法 | 生成 token | 停止原因 | 最终 cache / 未删除时的 cache | 删除轮数（实际/应有） | 评分 | 耗时 |
|---|---|---|---|---|---|---|---|
| precalculus/807 | Full | 1809 | eos | 1885 / 1885 | 0/0 | 正确 | 60 s |
| precalculus/807 | OBCache | 1678 | eos | 986 / 1754 | 3/3 | 正确 | 89 s |
| intermediate_algebra/1994 | Full | 5489 | eos | 5628 / 5628 | 0/0 | 正确 | 185 s |
| intermediate_algebra/1994 | OBCache | 5362 | eos | 1149 / 5501 | 17/17 | 正确 | 286 s |
| algebra/2584 | Full | 2813 | eos | 2889 / 2889 | 0/0 | 正确 | 92 s |
| algebra/2584 | OBCache | 2864 | eos | 892 / 2940 | 8/8 | 正确 | 159 s |

Full 的解码速度约为 30 tok/s，OBCache 约为 18.5 tok/s；后者包含 beacon 池维护的开销。显存峰值约 7.9–8.6 GB（allocated）。`results/qwen3_4b_speedprobe_t1_n1536/` 是 1 题、1536 token 的测速运行，两条输出都被截断。

## 5. 在 Skipjack 上运行

集群现状（2026-12-05）：`interactive_gpu` 只提供 `gpu:3g.40gb` 切片，课程指南写的 `2g.20gb` 现在申请不到；`MaxMemPerCPU=2000M`；**每个用户同一时间只能提交 1 个任务**。conda 环境名为 `obcache`（Python 3.12、torch 2.11.0+cu128、transformers 5.3.0）。

```bash
# 登录节点，仓库根目录 ~/nlpss-obcache
OUT=results/<新目录> TASKS=3 MAX_NEW=8192 METHODS="full obcache" \
  sbatch scripts/slurm_math500_baseline.sbatch
squeue -u $USER                      # 查看排队/运行状态
tail -f logs/obcache-baseline-<JOBID>.out
# 超过 4 小时被中止后，用同一个 OUT 加 RESUME=1 重新提交，会跳过已完成的记录
```

可以用环境变量调整：`MODEL_ID`、`OFFSET`、`DECODE_MAX`/`DECODE_MIN`、`THINKING=on|off`。

## 6. 开发集 baseline（2026-12-05，greedy 解码）

开发集固定为 MATH-500 第 0–29 行，见 `data/math500/dev_r000-029.json`。逐题比较和人工检查见 `results/q4b_dev_r000-029_compare.md`。

| 方法 | 正确 | 错误 | 截断（无最终答案） | cache 检查 | 平均生成 token | 总耗时 |
|---|---|---|---|---|---|---|
| Full | 27 | 0 | 3 | 30/30 | 5240 | 105.5 min |
| OBCache 512→384 | 21 | 0 | 9 | 30/30 | 7395 | 207.5 min |

以上为 **greedy 解码**结果。runner 对 logits 取 argmax，没有使用 Qwen3 推荐的采样设置。在本轮设置下，压缩伴随更多截断和更长生成：有 6 题 Full 能答对，OBCache 却写满 16384 token 仍未结束。本轮没有出现错误最终答案，但这不能推广为压缩不会导致答错。循环现象也不能全部归因于压缩，因为 Qwen3 官方提醒 thinking 模式下的 greedy 解码本身就可能导致重复。按固定分母计算的预算内正确率为：Full 90%，OBCache 512→384 70%。

## 7. 解码方式诊断（2026-12-06）

runner 现已支持 `--decoding sample`，即 Qwen3 推荐的 T=0.6、top_p=0.95、top_k=20、min_p=0，同时支持 `--seed` 和 `--rows`。每题种子为 seed+行号，所有方法相同。在开发集 Level 5 的 10 题上做了配对诊断，见 `results/q4b_diag_level5_compare.md`。

- 采样消除了 greedy 下的逐字循环。
- 但 Full 和 OBCache 512→384 的截断题集合没有变化。在 3 道题上，OBCache 截断而 Full 能完成，这一现象在两种解码下都出现。
- 样本小、只有单个种子，不作为性能结论。
- 后续统一使用哪种解码，需要小组决定。

## 8. 获取代码与集群辅助脚本

这一版放在共享分支 `emily/a-baselines`，尚未合并到 main：

```bash
git fetch origin
git switch emily/a-baselines        # 第一次会自动创建本地分支并跟踪 origin/emily/a-baselines
```

- runner 的新参数：`--decoding sample`、`--seed`、`--rows`、`--resume`、`--thinking`、`--offset`、`--device`、`--dtype`。sbatch 通过环境变量 `ROWS`、`DECODING`、`SEED` 等传入。
- 逐题比较：`python scripts/compare_baselines.py OUT.md DIR1 DIR2 ...`。目录可以写成 `DIRa+DIRb`，合并不同题目的运行；合并前会检查设置是否一致，同一方法下的题目 ID 不能重复。
- 集群辅助脚本见 `scripts/cluster/README.md`。
- 后续统一使用 Qwen3 推荐的采样设置：T=0.6、top_p=0.95、top_k=20、min_p=0，每题种子为 42+行号，所有方法使用相同种子。现有 greedy 结果保留，作为诊断结果。
- 采样开发集还有三组补跑在进行中：Full 剩余 20 题、OBCache 512→384 剩余 20 题、OBCache 1024→768 全部 30 题。完成后会提交到同一分支。
