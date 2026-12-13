# A 部分交接：baseline、统一设置与 B/C 接口

这是 A（Emily：模型、baseline、接入接口）唯一的交接入口。文中命令、行号和默认值都已按分支 `emily/a-baselines` 上的代码核对过（最近一次 2026-12-07）。“代码已存在”不等于“实验已做完”：哪些已验证、哪些没开始，见第 1 节。报告用的英文初稿（模型与 baseline 设置、结果、限制）在 `reports/A_baseline_writeup.md`。

## 组员现在先做什么

- **所有人**：按第 1.3 节取 `emily/a-baselines` 分支，在**自己的** Skipjack 账号上按第 3.1 节装环境、下载模型。每人同一时间只能提交 1 个 Slurm 任务。
- **B、C**：A 的三组 baseline 已全部完成，现在就可以开始。**建议**先在 512→384 预算下完成核心补偿比较（1024→768 作为较宽松预算的参考；正式预算方案待组内确认）。**建议**分工：B 跑 `beacon_validated`，C 跑 `recent` 和 `beacon_always`。先在第 0、3 行上做小检查（第 3.3 节），测清楚补偿方法在 GPU 上的速度和接受率，再跑完整开发集（第 3.4 节）。改代码前先看第 4 节：两人会改同一个文件。
- **D**：负责第 25 行的评分复核（`reports/D_评分复核_row25.md`）和所有结果的统一评分；用 `scripts/check_run.py` 核对结果目录（第 5.2 节），开始搭报告框架。
- **A**：三组采样 baseline（Full、OBCache 512→384、OBCache 1024→768）已完成并核实，来源和配置见第 5.1 节，结果见第 5.4 节和 `results/q4b_dev_sample_compare.md`。接下来支持 B/C 跑通、维护 runner、写报告的模型与 baseline 部分。针对 proposal 反馈（信息损失和成本）新增了 next-token KL 重放：试跑 3 题和 part1 共 32 题已完成，part2、part3 由其他组员在跑，见第 5.6 节。英文初稿第 6 节写了方法、计时口径和 35 题的中期结果。

---

## 1. 当前状态与分支

### 1.1 分支

- 代码和结果都在共享分支 `emily/a-baselines`：<https://github.com/lyujiandao/nlpss-obcache/tree/emily/a-baselines>
- **已于 2026-12-07 快进合并到 main**（没有走 PR，由 A 直接合并）。合并时 main 与 `emily/a-baselines` 内容完全相同，两者都可以用。之后 B/C 的改动从 main 开分支（第 4.3 节）。

### 1.2 进度

| 状态 | 内容 |
|---|---|
| 已完成并核实 | Qwen3-4B 在 Skipjack 上跑通；Full 不删除、OBCache 按预算删除（cache 大小和删除轮数逐条检查）；greedy 下 Full 和 OBCache 512→384 跑完开发集 30 题；采样与 greedy 在 10 道 Level 5 题上的配对诊断（Full + OBCache 512→384）；**采样开发集 30 题三组 baseline：Full、OBCache 512→384、OBCache 1024→768，三阶段补跑全部完成**（2026-12-06，job 2583830、2586256、2593800；来源与配置见第 5.1 节，结果见第 5.4 节）；**Full 和 OBCache 1024→768 扩展到第 0–99 行（100 题）**（2026-12-07/08，第 30–59 行 job 2627961、2628704，第 60–99 行 job 2635665、2636614；见第 5.1、5.4 节）；runner 支持采样、`--rows`、续跑、补偿超参数命令行参数 |
| 代码已就绪，但还**没有**在 Qwen3-4B 上跑过 | 三种补偿方法 `recent`、`beacon_always`、`beacon_validated`。只在 CPU 上用 Qwen3-0.6B 做过逻辑检查（第 3.6 节），不能当实验结果 |
| 未开始（按组内约定暂不启动） | 正式 100 题评测、LongBench、第二个模型、大规模调参 |

### 1.3 获取分支（本地或集群都一样，不会丢本地修改）

```bash
cd ~/nlpss-obcache                  # 你的仓库目录
git status                          # 先看有没有未提交的修改
git stash push -u -m "before a-baselines"   # 只有上一步显示有修改才需要；之后用 git stash pop 取回
git fetch origin
git switch emily/a-baselines        # 本地还没有这个分支时，会自动建立并跟踪 origin/emily/a-baselines
git pull --ff-only                  # 本地已有这个分支时，用这一句更新
```

合并后也可以直接用 main：`git switch main && git pull --ff-only`。在 main 的基础上开自己的分支，例如 `git switch -c b/compensation origin/main`。不要直接往 main 或 `emily/a-baselines` 推送自己的算法改动（第 4.3 节）。

---

## 2. 统一设置

| 项目 | 组内统一值 | 说明 |
|---|---|---|
| 模型 | `Qwen/Qwen3-4B`，HF snapshot `1cfa9a7208912126459214e8b04321603b3df60c` | FP16，eager attention，batch=1，逐 token 解码 |
| 数据 | `HuggingFaceH4/MATH-500` revision `6e4ed1a2…`，本地文件 `data/math500/test.jsonl`（sha256 `35dc4108…`，见 `data/math500/source.json`） | runner 总是读这个完整文件，按**原始行号**取题 |
| 开发集 | MATH-500 第 0–29 行，清单见 `data/math500/dev_r000-029.json` | 用于调试和开发。所有结论都标为探索性 |
| 诊断子集 | 第 1、9、11、12、15、22、23、24、25、26 行（开发集里的 Level 5），清单见 `data/math500/diag_dev_level5.json` | 是看过 greedy 结果后才选的，只能做诊断 |
| prompt | runner 里的 `PROMPT_TEMPLATE`（第 23 行），用 chat template | 只评 `</think>` 之后的文本 |
| thinking | 开启 | |
| 解码 | 采样：T=0.6、top_p=0.95、top_k=20、min_p=0（Qwen3 官方 thinking 模式推荐值） | 已有的 greedy 结果保留，只作诊断 |
| 种子 | 每题种子 = 42 + **原始行号**，所有方法相同 | 分批跑时用 `ROWS`/`OFFSET` 选题，种子仍按原始行号算，不会重新编号。**不要**为了分批去改 `SEED` |
| 生成上限 | `max_new_tokens=16384` | |
| KV 预算 | 题目（prompt）KV 全部保留，**只给生成 KV 设预算**：某层生成 KV 达到 `decode_max` 时删到 `decode_min`，其中包含强制保留的最近 `protected_recent=16` 个位置 | 每层 cache 不超过 `prompt + decode_max − 1`。预算是固定 token 数，不是比例 |
| 调试预算 | 512→384 | 先用它在开发集上调试 |
| 1024→768 | OBCache 采样 30 题已完成（第 5.4 节） | 不要因为它删得少就排除，也不要因为 512 掉分多就选 512 |
| 正式预算 | **待组内决定** | 见文末“待决定事项” |
| 补偿超参数 | `beacon_count=16`、`recent_count=16`、`ridge=0.01`、`update_states=8`、开启 future diagnostics | 改动只用于消融，必须写进报告 |

两个预算数字（1024→768、512→384）都是 A 沿用原代码 128→96 的 0.75 比例定的，没有更深的依据。

### 2.1 默认值对照：哪些必须显式传

runner 和 sbatch 的默认值为了让旧命令保持原意，都**不等于**组内设置。下表为核对结果：

| 设置 | runner 默认（`scripts/run_beacon_math500.py`） | sbatch 默认（`scripts/slurm_math500_baseline.sbatch`） | 组内要求 | 每次都显式传？ |
|---|---|---|---|---|
| 题目 | `--tasks 3 --offset 0` | `TASKS=3 OFFSET=0` | `ROWS=$(seq -s, 0 29)`，或小检查用 `ROWS=0,3` | **是** |
| 解码 | `--decoding greedy` | `DECODING=greedy` | `sample` | **是** |
| 采样参数 | 0.6 / 0.95 / 20 / 0.0 | 不单独设，沿用 runner 默认 | 0.6 / 0.95 / 20 / 0.0 | 否（不要改） |
| 种子 | 42 | `SEED=42` | 42 | 建议写上 |
| 生成上限 | 384 | `MAX_NEW=8192` | 16384 | **是** |
| 预算 | 128→96 | 1024→768 | 调试用 512→384，正式待定 | **是** |
| thinking | on | on | on | 建议写上 |
| 方法 | 全部 5 种 | `"full obcache"` | 按分工 | **是** |
| 模型 | 必填 `--model` | `MODEL_ID=Qwen/Qwen3-4B`，会解析成本地 snapshot | 同左，snapshot `1cfa9a72…` | 否（看日志核对） |
| dtype | float16 | float16 | float16 | 否 |
| 补偿超参数 | 16 / 16 / 16 / 0.01 / 8，diagnostics 开 | 不单独设；只能通过 `RUNNER_ARGS` 改 | 同 runner 默认 | 否；消融时用 `RUNNER_ARGS` |
| 输出目录 | `results/beacon_obcache_math500_smoke` | `OUT` 必填 | 每次用新目录 | **是** |

本次对 sbatch 的改动只有两处，都不改变已有命令的结果：
1. 新增 `RUNNER_ARGS`（默认空），原样追加到 runner 命令末尾，用来传 `--ridge`、`--update-states` 等；
2. 在文件开头加了说明，提醒默认值不是组内设置。

runner 新增的 `--beacon-count`、`--recent-count`、`--protected-recent`、`--ridge`、`--update-states`、`--no-future-diagnostics` 默认值和原来写死的值完全相同。这几个值会写进 `config.json`，续跑时也会核对。

注意：这次提交改了 runner，所以它的 sha256 和已提交的采样结果目录里记录的 `64e5e33f…` 不同。改的只是参数入口，默认行为不变（在集群隔离副本 `~/obc-test` 里核对过：greedy 输出逐字一致，见第 3.6 节）。A 的所有采样 baseline（诊断 10 题和三组补跑）都是用旧版 runner `64e5e33f…` 跑的；B/C 用新版 runner 跑出的结果，`code_sha256.json` 里的 runner 哈希会不同，这是预期的，press 文件哈希不变（`281249ba…`）就说明删除逻辑相同。

---

## 3. 运行命令

所有命令都在 Skipjack **登录节点**的仓库根目录 `~/nlpss-obcache` 下执行。登录节点只用来装环境、提交任务、看进度，**不要直接在登录节点上跑 GPU 推理**。每个人用自己的账号，不要用别人的账号或 SSH 配置。

### 3.1 一次性准备（各自账号）

```bash
# 1) 代码：用自己的 GitHub 凭据 clone，路径放在 ~/nlpss-obcache（集群辅助脚本按这个路径写）
cd ~ && git clone https://github.com/lyujiandao/nlpss-obcache.git && cd nlpss-obcache && git switch emily/a-baselines
mkdir -p logs                                   # sbatch 的日志写在 logs/，目录必须存在

# 2) 环境：sbatch 固定执行 source ~/miniconda3/etc/profile.d/conda.sh 并激活 obcache
#    没有 ~/miniconda3 的话，先装：
#    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && bash ~/miniconda.sh -b -p ~/miniconda3
source ~/miniconda3/etc/profile.d/conda.sh
conda create -y -n obcache python=3.12 && conda activate obcache
pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
grep -v -E "^(torch|flash-attn)" kvpress/requirements.txt > /tmp/req_$USER.txt && pip install --no-cache-dir -r /tmp/req_$USER.txt
pip install --no-cache-dir --target .runtime/math_grader -r kvpress/requirements-math500.txt   # 评分依赖，隔离安装

# 3) 模型（约 8 GB，放在 home；/scratch 已满）
hf download Qwen/Qwen3-4B
ls ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/   # 应为 1cfa9a7208912126459214e8b04321603b3df60c；不是的话先告诉 A
```

A 的环境版本：Python 3.12、torch 2.11.0+cu128、transformers 5.3.0、math-verify 0.9.0。GPU 是 A100 MIG `3g.40gb`。集群限制（2026-12）：`interactive_gpu` 只提供 `gpu:3g.40gb`（课程指南里的 `2g.20gb` 申请不到），每 CPU 最多 2000M 内存，单个任务最长 4 小时，**每个用户同时只能提交 1 个任务**。

### 3.2 统一设置的提交模板

下面每条命令都把**全部共同参数**显式写出：模型、解码与采样参数、种子、生成上限、thinking、dtype、预算，以及补偿超参数（通过 `RUNNER_ARGS` 传入，取值与默认值相同，写出来只是为了不依赖默认值）。只需改 `OUT`、`ROWS`、`METHODS`，以及预算（预算要和对照的 baseline 一致）。

```bash
cd ~/nlpss-obcache
OUT=results/<新目录名> ROWS=<行号> METHODS="<方法>" \
MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.01 --update-states 8" \
  sbatch scripts/slurm_math500_baseline.sbatch
```

第 3.3、3.4 节的命令都在本地做过空跑核对（2026-12-07）：去掉 GPU 和模型加载，用 sbatch 原本的参数拼接方式调用 runner，到写出 `config.json` 为止。得到的设置与 `check_run.py` 核对的全部组内设置项一致，不会产生设置相关的 WARNING（模型路径在空跑中用了同一 snapshot 名的占位路径）。模型、题目、解码、种子、生成上限、thinking、dtype、预算、补偿超参数和 `diagnostic_shadow_caches` 都与 A 的 OBCache 512→384 目录一致；第 0、3 行和第 0–29 行的题目内容也与 A 的目录相同。没有在 GPU 上实际提交。

方法名只有这 5 个（`kvpress/presses/beacon_obcache_press.py` 第 170 行会检查）：`full`、`obcache`、`recent`、`beacon_always`、`beacon_validated`。

目录命名建议：`results/q4b_dev_sample_<方法>_b<decode_max>_<题目>`，例如 `results/q4b_dev_sample_beacon_validated_b512_all30`。如果目录里已有 `records.jsonl`，runner 会拒绝写入，不会覆盖旧结果。

### 3.3 先做小检查（B、C 各自先做）

在两道短题上各跑一次（采样 Full 下第 0、3 行分别为 1979 和 2231 token，OBCache 512→384 下分别删除 13、14 轮）：

```bash
# B（建议分工）
OUT=results/q4b_check_sample_beacon_validated_b512_r0-3 ROWS=0,3 METHODS="beacon_validated" \
MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.01 --update-states 8" \
  sbatch scripts/slurm_math500_baseline.sbatch

# C（建议分工）：两种方法放在一个任务里（每人同时只能有 1 个任务）
OUT=results/q4b_check_sample_recent_always_b512_r0-3 ROWS=0,3 METHODS="recent beacon_always" \
MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.01 --update-states 8" \
  sbatch scripts/slurm_math500_baseline.sbatch
```

跑完后执行 `python scripts/check_run.py results/<上面的 OUT>`，应当输出 `CHECK_PASSED`，没有 FAIL，也没有关于设置的 WARNING。同时看看补偿接受率、每题耗时和峰值显存，用这些估算完整开发集需要几个 4 小时任务。小检查目录不进入主结果表。

### 3.4 完整开发集

```bash
# B/C 的补偿方法（按第 6 节的建议分工，一人一个配置，不要重复跑）
# B：beacon_validated
OUT=results/q4b_dev_sample_beacon_validated_b512_all30 ROWS=$(seq -s, 0 29) METHODS="beacon_validated" \
MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.01 --update-states 8" \
  sbatch scripts/slurm_math500_baseline.sbatch

# C：recent（前一个任务结束后再提交下一个）
OUT=results/q4b_dev_sample_recent_b512_all30 ROWS=$(seq -s, 0 29) METHODS="recent" \
MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.01 --update-states 8" \
  sbatch scripts/slurm_math500_baseline.sbatch

# C：beacon_always
OUT=results/q4b_dev_sample_beacon_always_b512_all30 ROWS=$(seq -s, 0 29) METHODS="beacon_always" \
MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.01 --update-states 8" \
  sbatch scripts/slurm_math500_baseline.sbatch
```

512→384 的核心比较完成后，如果组内决定加 1024→768 的补偿对照，命令只改 `DECODE_MAX=1024 DECODE_MIN=768` 和 `OUT`（目录名中的 `b512` 改为 `b1024`），对照的 baseline 是 `results/q4b_dev_sample_obcache_b1024_all30`。

比较设计（都在同一预算下）：
- `recent` 对 `beacon_validated`：两者**都做验证**，probe 总数都是 32（`recent` 是 32 个近期 query；`beacon_validated` 是 16 个历史 beacon 加 16 个近期 query），区别只在 probe 的来源。
- `beacon_always` 对 `beacon_validated`：probe 相同，区别只在**验证开关**（`beacon_always` 不验证、总是接受）。
- 三种补偿方法都和同预算的 OBCache（只删除不补偿）以及 Full 比较。

Full 和 OBCache 由 A 运行，其他人**不要重跑**（已有结果见第 5.1 节）。下面两条只说明复现方式（与 A 的运行设置相同；A 当时没有写 `RUNNER_ARGS`，用的是取值相同的默认值）：

```bash
OUT=results/q4b_dev_sample_full_all30_repro ROWS=$(seq -s, 0 29) METHODS="full" \
MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.01 --update-states 8" \
  sbatch scripts/slurm_math500_baseline.sbatch
OUT=results/q4b_dev_sample_obcache_b512_all30_repro ROWS=$(seq -s, 0 29) METHODS="obcache" \
MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.01 --update-states 8" \
  sbatch scripts/slurm_math500_baseline.sbatch
```

Full 虽然不删除，也要写 `DECODE_MAX/MIN`：合并目录时会核对这两个值。

消融（只在主比较完成后、组内同意时再做）：在 `RUNNER_ARGS` 里只改要消融的那一项，并且用新目录：

```bash
OUT=results/q4b_dev_sample_beacon_validated_b512_ridge0.1_all30 ROWS=$(seq -s, 0 29) METHODS="beacon_validated" \
MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.1 --update-states 8" \
  sbatch scripts/slurm_math500_baseline.sbatch
```

参考耗时（采样、30 题、3g.40gb，各题耗时相加）：Full 111.7 分钟；OBCache 512→384 208.1 分钟；OBCache 1024→768 167.2 分钟（greedy 下 Full 105 分钟、OBCache 512→384 207 分钟）。补偿方法还没在 GPU 上测过，而且多了拟合和诊断开销，30 题很可能需要 2 个以上的 4 小时任务。超时之后按第 3.5 节续跑。

### 3.5 看进度、续跑

```bash
squeue -u $USER                                    # 排队/运行状态
tail -f logs/obcache-baseline-<JOBID>.out          # 每题完成时会输出一行：行号 方法 tokens 停止原因 cache 删除轮数 cache_ok 评分 耗时
bash scripts/cluster/progress.sh <JOBID>           # 只看状态和每题结果行
wc -l results/<OUT>/records.jsonl                  # 已完成的记录数
sacct -j <JOBID> -o JobID,State,Elapsed            # 结束后看状态：COMPLETED / TIMEOUT / FAILED
```

任务超时（TIMEOUT）后续跑：

1. **先确认没有别的东西在续跑同一个目录**：`squeue -u $USER` 里没有相关任务；`pgrep -af chain_` 里也没有在盯这个目录的接力脚本。否则可能重复提交。
2. 运行 `python scripts/check_run.py results/<OUT>`。如果提示某行不是合法 JSON（任务在写入时被杀），只删掉那一行残缺记录，其他记录不要动。
3. 用**完全相同的环境变量**，加 `RESUME=1`、同一个 `OUT` 重新提交。runner 会跳过已完成的（题目, 方法），并核对 `config.json`；模型、题目、解码、种子、预算或补偿超参数只要有一项不同，就会拒绝续跑。

```bash
OUT=results/q4b_dev_sample_beacon_validated_b512_all30 RESUME=1 ROWS=$(seq -s, 0 29) METHODS="beacon_validated" \
MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.01 --update-states 8" \
  sbatch scripts/slurm_math500_baseline.sbatch
```

如果想自动续跑，可以在登录节点后台挂接力脚本。它会等任务结束，超时且记录不全时自动带 `RESUME=1` 重新提交：

```bash
cp scripts/cluster/*.sh logs/
setsid nohup bash logs/chain_resume.sh <JOBID> results/<OUT> 30 \
  ROWS=$(seq -s, 0 29) METHODS="beacon_validated" MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 \
  RUNNER_ARGS="--temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 --dtype float16 --beacon-count 16 --recent-count 16 --protected-recent 16 --ridge 0.01 --update-states 8" \
  > logs/chain_<JOBID>.log 2>&1 < /dev/null &
```

更多脚本见 `scripts/cluster/README.md`。

### 3.6 确认参数确实生效

- `python scripts/check_run.py results/<OUT>`：打印 `config.json` 里的实际设置。和组内设置不同的项会列成 WARNING（greedy 诊断目录出现解码相关的 WARNING 是正常的）。硬性问题列成 FAIL：缺题、重复、种子不等于 42+行号、cache 检查失败、Full 出现删除、停止原因异常、记录残缺。
- 日志开头会打印主机名、GPU、`model snapshot: …/1cfa9a72…`，以及两个检查脚本的结果。
- `code_sha256.json` 记录这次运行实际用到的 press、评分和 runner 文件的哈希。`config.json` 里的 `git_commit` 只是集群仓库的 HEAD，不包含未提交的修改（A 早期的结果目录就是这样），所以以 `code_sha256.json` 为准。
- 已做过的逻辑检查（CPU、Qwen3-0.6B）：续跑（`scripts/cluster/resume_test.sh`）、采样可复现性（`sampling_test.sh`）、top-k/top-p 过滤（`filter_test.sh`）。新增的补偿参数也在隔离副本里检查过：默认值下 greedy 输出逐字不变；自定义值会写进 config；5 种方法都按预期删除，cache 检查通过，接受数分别为 `recent` 853/896、`beacon_always` 896/896、`beacon_validated` 817/896。这只是逻辑检查，不是结果。

### 3.7 改了 `beacon_obcache_press.py` 之后的回归检查（B/C）

B、C 的改动不应影响 `full` 和 `obcache` 的输出。改完后在第 0 行用 greedy 跑一次，和 A 的开发集记录对比：

```bash
OUT=results/q4b_regress_greedy_b512_r0_<你的分支名> ROWS=0 METHODS="full obcache" \
DECODING=greedy SEED=42 MAX_NEW=16384 THINKING=on DECODE_MAX=512 DECODE_MIN=384 sbatch scripts/slurm_math500_baseline.sbatch
# 结束后：
python - results/q4b_regress_greedy_b512_r0_<你的分支名> <<'PY'
import json,sys
new={r["method"]:r for r in map(json.loads,open(sys.argv[1]+"/records.jsonl"))}
old={"full":"results/q4b_dev_r000-029_full","obcache":"results/q4b_dev_r000-029_obcache_b512"}
for m,d in old.items():
    ref=next(r for r in map(json.loads,open(d+"/records.jsonl")) if r["task"]==0)
    print(m,"same text:",new[m]["text"]==ref["text"],"same eviction indices:",
          [e["index_sha256"] for e in new[m]["events"]]==[e["index_sha256"] for e in ref["events"]])
PY
```

预期两项都为 True（同样的 GPU 型号和软件版本）。如果不一致，先找 A 一起查，再决定结果能不能用。

---

## 4. B/C 接入位置与协作

### 4.1 代码位置（`kvpress/presses/beacon_obcache_press.py`，行号按本分支）

所有逻辑都在一个 forward hook `_hook`（第 195 行）里。它挂在每层 `self_attn` 上（第 276 行），在该层 attention 算完之后执行。`full` 方法不挂任何 hook（第 196 行和第 274 行），所以不会删除。

| 步骤 | 位置 | 说明 | 归属 |
|---|---|---|---|
| 取当前 K、V | 第 204 行 `keys,values = entry.keys,entry.values` | `entry = cache.layers[layer]`，形状 `[1, kv_heads, T, head_dim]`，已含当前 token，K 已做 RoPE | A（不改） |
| 取 query | 第 207 行 `get_prerope_query_states` | pre-RoPE query，形状 `[1, q_heads, t, head_dim]`；prefill 时 `t` = 题目长度，decode 时 `t=1` | A（不改） |
| 建 probe 池 | 第 214 行 `BeaconQueryBank(...)` | `recent` 方法的池里只有近期 query，共 `beacon_count+recent_count=32` 个；`beacon_*` 方法为 16 个历史 beacon 加 16 个近期 query。两种方案的 probe 总数相同 | C |
| 更新 probe 池 | 第 225 行 `bank.update(pre,pos)`；类定义在第 41 行（`update` 第 48 行，FPS 选择 `per_head_fps` 第 20 行） | 只用到当前已经生成的 query | C |
| 触发删除 | 第 226 行 | 生成 KV 少于 `decode_max` 时直接返回 | A（不改） |
| OBCache 打分 | 第 234 行 `score_from_attention` | 用最近 16 个 query 打分（OBCache-K） | A（不改） |
| 保留位置 | 第 238–241 行 → `indices` | 形状 `[1, kv_heads, prompt+decode_min]`，是要保留的物理下标：题目全部保留，加上打分选出的中间部分，再加最近 16 个。每个 KV head 保留的位置可以不同 | A（不改） |
| 只删除（`obcache`） | 第 243 行分支 | 直接 gather，不补偿 | A（不改） |
| 补偿用的 probe | 第 249–254 行 | `recent`：近期 query；`beacon_*`：`bank.observation()`（第 65 行），返回经过 RoPE 的 probe、对齐后的位置和来源 token 位置 | C |
| 拟合 | `fit_values`（第 105 行） | 对每个 KV head，在被保留的生成位置中选 `update_states` 个，解 ridge 最小二乘，只改这些位置的 value；key 不变，题目 KV 不变 | B |
| 拟合组/验证组划分 | 第 125 行 `role = (sources...%2)` | 按来源 token 位置的奇偶划分，同一个来源 token 不会同时进入两组 | C |
| 接受或回退 | 第 142 行判断，第 144 行写入候选值；第 112 行 `compact_v = baseline_v.clone()` 是回退时用的默认值（即直接删除的结果） | `recent` 和 `beacon_validated` 要求验证误差严格下降才接受；`beacon_always` 不做验证（第 256 行传入 `validate=self.method!="beacon_always"`）。**目前没有“recent + 不验证”这个组合** | C（规则）/ B（候选值） |
| 写回 cache | 第 263–264 行 `entry.keys,entry.values = ck,cv`，同时更新 `key_positions` | 下一步解码就用压缩后的 cache。位置用绝对位置记录，不用物理下标 | A（不改） |
| 诊断 | `_future`（第 183 行）、`press.events`、`press.future_errors` | 每次删除都记录 `index_sha256`、各 head 是否接受、拟合前后的验证误差，以及删除后**下一个真实 query** 上的误差（这个 query 没有参与接受判断） | 共用 |

runner 把 `events`（含每个 head 的 `accepted/skipped/before/candidate/final`）和 `future_errors`（`before/after`）写进每条记录。`check_run.py` 会汇总接受率和下一个 query 上的误差。注意：被接受的那部分验证误差下降，有一部分是接受规则本身筛出来的，不能单独当作补偿有效的证据。

### 4.2 分工

- **B**：`fit_values` 里的拟合部分：目标、残差、更新哪些位置、ridge 求解、候选 value。
- **C**：`BeaconQueryBank`、`per_head_fps`、第 249–254 行的 probe 选择，以及 `fit_values` 里的 `role` 划分和 `accepted` 判断。
- **A**：runner、sbatch、预算和删除逻辑（第 196–247 行和第 263–276 行）、cache 检查。B/C 需要改这些地方时，先告诉 A。
- **D**：评分规则（`evaluation/math500_grading.py`）、`results/manual_reviews.json`、汇总和报告。

### 4.3 改同一个文件时怎么协调

- B 和 C 都会改 `fit_values`。**每人在自己的分支上改**（例如 `b/compensation`、`c/probes`，都从 `origin/main` 开出来；已经从 `origin/emily/a-baselines` 开的分支不用重开，两者合并时内容相同），改动尽量小。动到 `fit_values` 的签名或返回值之前，先在群里说一声。
- 合并顺序：A 的 `emily/a-baselines` 已于 2026-12-07 快进合并进 main。B、C 的改动建议各开各的 PR 合进 main，先合的人之后，后合的人 rebase 到最新 main 并解决冲突。不要 force push 共享分支或 main。
- 代码一改，`code_sha256.json` 就会变。同一张结果表里，同一种方法的结果要来自同一版代码；用不同版本代码跑出的结果不能合并（`compare_baselines.py` 不检查哈希，需要自己确认）。
- 每人只用自己的集群账号和自己的 GitHub 凭据。结果目录用新名字，不要覆盖别人的目录。

---

## 5. 结果、评分与验收

### 5.1 结果目录

已提交（提交 `bbc2e5d`），原始记录不会再改：

| 目录 | 内容 | job |
|---|---|---|
| `results/qwen3_4b_speedprobe_t1_n1536/` | 测速：1 题、1536 token，Full 约 30 tok/s，OBCache 约 18.5 tok/s | — |
| `results/qwen3_4b_baseline_smoke_t3_n16384/` | greedy smoke：3 题，Full / OBCache 1024→768，全部答对，cache 检查通过 | 2558610 |
| `results/q4b_dev_r000-029_full/` | greedy，Full，开发集 30 题 | 2558917 |
| `results/q4b_dev_r000-029_obcache_b512/` | greedy，OBCache 512→384，开发集 30 题 | 2560564 |
| `results/q4b_diag_level5_sample_full_obcache_b512/` | 采样，Full + OBCache 512→384，诊断子集 10 题 | 2567747 |
| `results/q4b_dev_r000-029_compare.md/.json` | greedy 开发集逐题比较，附人工检查说明 | — |
| `results/q4b_diag_level5_compare.md/.json` | 诊断子集上 greedy 与采样的比较 | — |

`results/beacon_obcache_math500_smoke/` 和 `results/probe_guided_qwen06b_*` 是初始提交里就有的 0.6B 旧结果，不属于本轮 baseline。

每个结果目录包含：`config.json`（实际设置）、`tasks.json`（题目）、`records.jsonl`（每个（题目, 方法）一条，含全文、评分、停止原因、cache 检查、删除事件、耗时、显存）、`baseline_summary.json`、`screening.json`（待复核条目）、`code_sha256.json`、`slurm_job_*.log`。

**三组采样 baseline（主对照，三阶段补跑已于 2026-12-06 全部完成，提交 `390cd79`）**

| baseline | 30 题由哪些记录组成 | job | 怎么复用 |
|---|---|---|---|
| Full | `q4b_diag_level5_sample_full_obcache_b512`（`full`，第 1、9、11、12、15、22、23、24、25、26 行）+ `q4b_dev_sample_full_rest20`（其余 20 行） | 2567747 + 2583830 | 两个目录合并，只取 `full` 记录 |
| OBCache 512→384 | `q4b_diag_level5_sample_full_obcache_b512`（`obcache`，同 10 行）+ `q4b_dev_sample_obcache_b512_rest20`（其余 20 行） | 2567747 + 2586256 | 两个目录合并，只取 `obcache` 记录 |
| OBCache 1024→768 | `q4b_dev_sample_obcache_b1024_all30`（第 0–29 行） | 2593800 | 单个目录 |
| 逐题比较 | `results/q4b_dev_sample_compare.md/.json` | — | 由下面的命令生成 |

核对结果（2026-12-07 重新检查）：
- **题目与种子**：两部分行号不重叠，合起来正好是第 0–29 行；每题种子都是 42+原始行号，三组 baseline 相同。
- **记录与 cache**：每组 30 条记录，没有重复，`cache_check_passed` 全部为真。Full 没有删除；两种预算的删除轮数都等于理论值，截断题分别删除了 124 轮（512→384）和 60 轮（1024→768）。
- **代码版本**：四个目录的 `code_sha256.json` 完全相同：press `281249ba…`、评分 `b6f706dc…`、runner `64e5e33f…`。这版 runner 就是提交 `bbc2e5d` 里的 `scripts/run_beacon_math500.py`（`config.json` 里的 `git_commit` 是 `b6f2b3b`，原因见第 3.6 节）。当前分支上的 press 和评分文件哈希与之相同；runner 只多了参数入口（第 2.1 节）。
- **统一配置**：四个 `config.json` 中，模型 snapshot `1cfa9a72…`、prompt 模板、thinking on、采样 T=0.6/top_p=0.95/top_k=20/min_p=0、种子 42、`max_new_tokens=16384`、float16，以及补偿超参数 16/16/16/0.01/8 和 diagnostics 设置完全一致。预算：Full 和 512 的目录都写 512→384（Full 不删除），1024 目录写 1024→768。软件版本 torch 2.11.0+cu128、transformers 5.3.0、math-verify 0.9.0，都在同一节点 `ga130` 的 A100 MIG 3g.40gb 上运行。
- **性质**：三组 baseline 都是**同一组 30 道开发题、单一种子规则（42+行号）**下的结果，只能当探索性结果，不是正式评测。
- **第 25 行**：Full 第 25 行在 D 复核前按“其他待复核”计，不算正确。A 不替 D 填写人工判定，`results/manual_reviews.json` 里这一条仍是 `decision: null`。

`q4b_dev_sample_compare.md` 就是用下面这条命令生成的（同一（题目, 方法）不会被重复计数，设置不一致会直接报错）：

```bash
python scripts/compare_baselines.py results/q4b_dev_sample_compare.md \
  "results/q4b_diag_level5_sample_full_obcache_b512+results/q4b_dev_sample_full_rest20@full" \
  "results/q4b_diag_level5_sample_full_obcache_b512+results/q4b_dev_sample_obcache_b512_rest20@obcache" \
  results/q4b_dev_sample_obcache_b1024_all30
```

补偿方法加进来时，在命令末尾追加 B/C 的目录即可（预算相同的列放在一起比较）。比较报告要写到新文件名：`results/q4b_dev_r000-029_compare.md` 里有手写的人工检查说明，重新生成会把它覆盖掉。

**扩展到 100 题：Full 和 OBCache 1024→768，第 30–99 行（2026-12-07 至 12-08）**

按 A 的决定，只扩展这两组。第 30–59 行的 OBCache 512→384 交给另一位组员在其账号上跑（目录名建议 `results/q4b_sample_obcache_b512_r030-059`，命令与第 0–29 行设置相同）；第 60–99 行目前没有人跑 512→384。题目按行号取，在看到这些行的任何结果之前就固定，不按答案或难度挑选。

| 目录 | 内容 | job |
|---|---|---|
| `results/q4b_sample_full_r030-059/` | 采样，Full，第 30–59 行 | 2627961 |
| `results/q4b_sample_obcache_b1024_r030-059/` | 采样，OBCache 1024→768，第 30–59 行 | 2628704 |
| `results/q4b_sample_full_r060-099/` | 采样，Full，第 60–99 行 | 2635665 |
| `results/q4b_sample_obcache_b1024_r060-099/` | 采样，OBCache 1024→768，第 60–99 行 | 2636614 |
| `results/q4b_sample_r030-059_compare.md/.json`、`results/q4b_sample_r060-099_compare.md/.json` | 两段各自的 Full 对 1024→768 逐题比较 | — |
| `results/q4b_sample_r000-099_full_b1024_compare.md/.json` | 第 0–99 行合并后的 Full 对 1024→768 逐题比较 | — |

- 四个目录都通过 `check_run.py`（记录齐全、种子等于 42+行号、cache 检查全部通过），从集群下载后校验和一致。
- 代码与第 0–29 行完全相同（press `281249ba…`、评分 `b6f706dc…`、runner `64e5e33f…`），设置也逐项相同（Full 目录同样写 512→384）。都在节点 `ga130` 上运行。接力脚本是 `scripts/cluster/chain_r030-059.sh` 和 `chain_r060-099.sh`。
- 第 0–29 行是调试用的开发集，第 30–99 行在看结果前固定、没有用于调参。100 题合并结果仍是单种子结果。
- 100 题合并对照的生成命令：

```bash
python scripts/compare_baselines.py results/q4b_sample_r000-099_full_b1024_compare.md \
  "results/q4b_diag_level5_sample_full_obcache_b512+results/q4b_dev_sample_full_rest20+results/q4b_sample_full_r030-059+results/q4b_sample_full_r060-099@full" \
  "results/q4b_dev_sample_obcache_b1024_all30+results/q4b_sample_obcache_b1024_r030-059+results/q4b_sample_obcache_b1024_r060-099"
```

### 5.2 验收检查（每个结果目录都要做）

`python scripts/check_run.py results/<目录>`（只读）会检查：

- 每种方法的记录数是否等于预期题数（默认按 `config.json` 里的行号，也可以用 `--rows 0-29` 指定），有无缺题、多题或重复的（题目, 方法）；
- 种子是否等于 42+原始行号；与组内设置不同的配置项；
- `cache_check_passed`：Full 每层 cache 等于题目长度加已输入的生成 token 数，且没有删除；压缩方法每层 cache 不超过 `prompt + decode_max − 1`，删除轮数等于理论值，每次删除后保留 `prompt + decode_min` 个；
- 停止原因（`eos` / `length`）、截断题目、触发删除的题数；补偿方法的接受率和下一个 query 上的误差。

另外还要核对：要比较的几个目录之间，模型、解码、种子、生成上限、thinking 是否一致。`compare_baselines.py` 遇到列与列之间设置不一致时，会在报告开头加警告；合并同一列的多个目录（`+`）时，设置不一致会直接报错。

### 5.3 评分口径

- **只评 `</think>` 之后的文本**。如果写满 16384 token 时 thinking 还没结束，就视为没有最终答案。
- 评分器先提取括号匹配的 `\boxed{}`，再用 Math-Verify 判断数学等价。遇到以下情况，评分器不给对错（`correct=null`），而是标记 `needs_review`：没有答案、截断、`\boxed` 没闭合、出现多个不同的最终答案、解析失败。
- **预算内正确率 = 正确数 / 全部题数**，分母固定。其余情况分开统计，都算预算内未成功：

| 类别 | 含义 |
|---|---|
| 错误答案 | 给出最终答案，判错 |
| 截断无答案 | 写满 16384 token，没有最终答案 |
| 未截断无答案 | 正常结束，但没有最终答案 |
| 其他待复核 | 截断但提取到了答案，或者多个答案、解析失败等，等 D 判定 |

- **人工判定只对一条记录生效**：同一个结果目录、同一道题、同一种方法。判定写在 `results/manual_reviews.json`（字段 `source`、`unique_id`、`method`、`decision` 为 `correct` 或 `wrong`、`reviewer`、`rationale`），`compare_baselines.py` 和 `check_run.py` 都会自动应用。评分规则对所有记录统一适用，但别的方法、预算或种子下出现同类情况时，要各自加一条判定。原始 `grading` 字段永远不改。
- 第 25 行（`test/intermediate_algebra/1388.json`）：采样 Full（种子 67）输出 `\boxed{-2}, \boxed{1}`，标准答案为 `1,-2`，评分器标为“多个不同最终答案”。材料在 `reports/D_评分复核_row25.md`，判定由 D 决定，目前在 `results/manual_reviews.json` 里仍是待定（`decision: null`）。
- 扩展到 100 题后，Full 又有 3 条同类待复核记录，都是“多个不同最终答案”，判定由 D 决定，A 没有写入 `manual_reviews.json`：第 36 行（`test/intermediate_algebra/428.json`，输出 `\boxed{3}, \boxed{5}, \boxed{7}`，标准答案 `3, 5, 7`）；第 80 行（`test/intermediate_algebra/1849.json`，候选 `k = 8`、`501`，标准答案 `501`）；第 94 行（`test/prealgebra/1646.json`，候选 `130^\circ`、`130`，标准答案 `80`）。
- **是否触发删除**：每条记录都有 `eviction_rounds`。主结果始终包含全部题目。只统计触发了删除的题目，只能作为补充分析；比较报告里有“触发删除题数”这一列，以及单独一节“补充分析：仅限触发删除的题目”。

### 5.4 目前的结果（都是开发集上的探索性结果）

| 设置 | 方法 | 正确 | 错误答案 | 截断无答案 | 其他待复核 | 预算内正确率 | 平均生成 token |
|---|---|---|---|---|---|---|---|
| greedy，30 题 | Full | 27 | 0 | 3（第 9、18、26 行） | 0 | 0.900 | 5240 |
| greedy，30 题 | OBCache 512→384 | 21 | 0 | 9（多出第 10、11、15、17、21、25 行） | 0 | 0.700 | 7395 |
| 采样，诊断子集 10 题 | Full | 6 | 1（第 11 行） | 2（第 9、26 行） | 1（第 25 行） | 0.600 | 7114 |
| 采样，诊断子集 10 题 | OBCache 512→384 | 5 | 0 | 5（第 9、11、15、25、26 行） | 0 | 0.500 | 10457 |
| **采样，30 题** | Full | 24 | 1（第 11 行） | 4（第 7、9、18、26 行） | 1（第 25 行） | 0.800 | 5223 |
| **采样，30 题** | OBCache 512→384 | 21 | 0 | 9（第 9、10、11、15、17、18、21、25、26 行） | 0 | 0.700 | 7433 |
| **采样，30 题** | OBCache 1024→768 | 24 | 0 | 6（第 9、11、17、18、21、26 行） | 0 | 0.800 | 6141 |
| 采样，第 30–59 行 | Full | 28 | 0 | 1（第 32 行） | 1（第 36 行） | 0.933 | 3728 |
| 采样，第 30–59 行 | OBCache 1024→768 | 27 | 0 | 3（第 32、36、43 行） | 0 | 0.900 | 4257 |
| 采样，第 60–99 行 | Full | 37 | 0 | 1（第 96 行） | 2（第 80、94 行） | 0.925 | 4437 |
| 采样，第 60–99 行 | OBCache 1024→768 | 33 | 1（第 60 行） | 6（第 71、80、82、88、94、96 行） | 0 | 0.825 | 5786 |
| **采样，第 0–99 行** | Full | 89 | 1（第 11 行） | 6（第 7、9、18、26、32、96 行） | 4（第 25、36、80、94 行） | 0.890 | 4460 |
| **采样，第 0–99 行** | OBCache 1024→768 | 84 | 1（第 60 行） | 15 | 0 | 0.840 | 5434 |

100 题（Full 对 OBCache 1024→768，单种子，只是观察）：
- 预算内正确率 Full 0.890（95% Wilson 区间 0.81–0.94），1024→768 0.840（0.76–0.90）。Full 的 4 条待复核记录判定前都不算正确；如果 D 判第 25、36、80 行正确（第 94 行候选答案 130 与标准答案 80 不符），Full 最多为 92。
- 逐题：Full 答对而 1024→768 没答对的有 7 题（第 17、21、43、60、71、82、88 行；其中第 60 行是答错，其余是截断），反方向有 2 题（第 7、25 行）。把待复核算作未答对时共有这 9 道不一致的题，配对精确符号检验 p≈0.18，100 题单种子下仍不显著。
- 1024→768 的 16 个失败中 15 个是写满 16384 token 没有最终答案，1 个是答错（第 60 行，答 `(6, 31, 1)`，标准答案 `(6,31,-1)`）。所以“压缩预算的失败全部是截断”这个说法到 100 题时已不成立。
- 两者都答对的 82 题上，平均生成 token Full 2964、1024→768 3324；1024→768 在其中 43 题上更长，中位比值 1.01。
- 总耗时（各题相加）Full 300.8 分钟、1024→768 498.8 分钟，计时范围同上；峰值已分配显存 Full 10276 MiB、1024→768 7939 MiB。

采样 30 题的总耗时（3g.40gb，各题从 prefill 开始到解码结束的时间相加；OBCache 的时间包含不必要的 beacon 池维护，以及每次删除时把保留下标拷到 CPU 算哈希；baseline 不建 shadow cache）：Full 111.7 分钟，OBCache 512→384 208.1 分钟，OBCache 1024→768 167.2 分钟。峰值已分配显存（含约 7.5 GiB 权重）：Full 10276 MiB（出现在写满 16384 token 的题上），512→384 7856 MiB，1024→768 7938 MiB。两种预算下 30 题**全部**触发了删除，所以“仅限触发删除的题目”的补充分析和主结果相同。第 25 行 Full 的判定还在等 D，判定前按“其他待复核”计，不算正确。

采样 30 题的观察（单种子，只是观察）：
- 按 Full 有没有解出来分开看：Full 答对的 24 题里，512→384 截断了 4 题（第 10、15、17、21 行），1024→768 截断了 2 题（第 17、21 行）；反过来，Full 截断的第 7 行，两种预算都答对了；Full 待复核的第 25 行，1024→768 答对了。
- 1024→768 的预算内正确率和 Full 相同（0.800），但失败的题目不是同一批：Full 答对而 1024→768 截断的有 2 题（第 17、21 行），反方向也是 2 题（第 7 行，以及 Full 尚待复核的第 25 行）。Full 目前是 24 题确认正确、1 题待复核；如果 D 判第 25 行正确，Full 就是 25 题。单种子、30 题，**不能**把“正确数相同”解释为 1024→768 没有损失。Full 在第 7 行截断（greedy 下 3651 token 就答对了），也说明采样本身的波动不小。
- 错误答案只有 Full 第 11 行一题；两种压缩预算的失败全部是写满 16384 token 仍没有最终答案。
- 生成长度：三组都答对的 20 题上，平均生成 token 为 Full 2836、512→384 3485、1024→768 3011；512→384 在其中 13 题上比 Full 长（中位比值 1.11），1024→768 在 11 题上比 Full 长（中位比值 1.01）。逐题波动很大（比值 0.57–2.35），单种子下不能把差异归因于删除。
- 报告用的英文分析（逐题收益与损失、截断、长度、时间与显存的统计范围、限制）见 `reports/A_baseline_writeup.md`。

- greedy 下压缩伴随更多截断和更长的生成；这一轮没出现错误最终答案，但这不能推广成“压缩不会导致答错”。“压缩丢掉了中间推理信息，导致模型反复推导”只是待检验的假设。
- 采样消除了 greedy 下的两处逐字循环（Full 第 9 行、OBCache 第 15 行），但 OBCache 截断的题和 greedy 下是同一组。这不能说明循环只有一个成因。
- 采样诊断子集是看过 greedy 结果后选出的难题，正确率比全开发集低，不能和 30 题的数字直接对比。

### 5.5 限制（报告里要写明）

- 开发集只有 30 题，而且用于调试，结论都是探索性的。采样只用了一个种子规则（42+行号），样本小，不能说明稳定的泛化收益。
- 耗时是 A100 MIG 3g.40gb 上、Python 逐 token 循环、eager attention 下测的。`obcache` 方法也会维护 beacon 池（不必要的开销），补偿方法还会为下一个 query 的误差诊断复制 shadow cache。所以这些耗时不代表优化后的部署性能，报告中每个时间数字都要注明计时范围，以及诊断和池维护是否开启。
- 显存只记录 `torch.cuda.max_memory_allocated` 和 `max_memory_reserved`，包含模型权重（约 7.5 GiB）和诊断用的 shadow cache，不等于部署时所需的最小显存。
- 只支持 batch=1、Qwen3 类模型、`DynamicCache`、逐 token 解码。
- 原始记录永远不覆盖。runner 拒绝写已有目录（除非 `--resume`，而续跑只追加）；任务中断时，只删除写了一半的最后一行；汇总表和比较报告都写成新文件。

### 5.6 信息损失：next-token KL 重放（回应 proposal 反馈；目前只有 3 题试跑）

**目的**：proposal 反馈建议量化删减造成的“信息损失”（可用 loss 变化等宽松估计），并报告方法成本。准确率结果全部保留，**不重跑生成**。这里新增一个确定性的附加测量，回答“补偿对 attention 输出的局部恢复（B 的 MSE）有没有传到模型最终的预测分布”。

**做法**（`scripts/run_kl_replay.py`）：
- 取 A 的采样 Full 输出（第 0–99 行，seed 42+行号），重新 tokenize 后逐 token 喂给 Full 和各压缩方法。每种方法有自己的 cache 和 `BeaconOBCachePress`，代码路径与正式生成相同，所有方法读完全相同的 token 前缀，不采样。
- 每一步比较整个词表上的预测分布（原始 logits 的 softmax，T=1，在 top-k/top-p 过滤之前）：
  - **KL(P_Full‖P_方法)**：主指标；
  - **NLL 增加**：Full 实际生成的下一个 token 在该方法下的 NLL 减去 Full 自己的 NLL，辅助指标；
  - 与 Full 首选 token 一致的比例。
- 窗口：每个方法首次删减后的 2048 步，也就是第 [decode_max, decode_max+2048) 步；每题最多重放 3072 步。
- 默认比较 `obcache` 和 `beacon_validated`，两个预算 512→384 和 1024→768，补偿超参数为组内设置。用 `--variants` 可以加 C 的 `recent`、`beacon_always`。

**内置检查**（每题都做，全部写进记录）：
- **重放的 token 是否就是原始生成的 token**：重放 Full 时，用原 seed 在每一步重新采样，要求和重新 tokenize 的 token 逐个一致。一致就说明重放序列与原始生成相同，等价于完整重跑，重新 tokenize 没有引入误差。另外核对 token 数和 decode 回原文。
- 首次删减之前，各方法的 KL 必须为 0。
- 删减轮数和 cache 长度检查与 runner 相同。

**计时**：每个方法的每次前向单独同步计时，包括 hook 里的打分、删减和拟合。所有方法处理的 token 相同，所以耗时差就是方法本身的开销，不受输出长度影响。shadow 诊断关闭（它不改变 cache）。

**试跑**（job 2736996，2026-12-12，A100 MIG 3g.40gb；行 33、67、89，预先按 Full 长度 > 3072 选出，与 KL 结果无关）：`results/q4b_kl_replay_pilot/`
- 3 题的检查全部通过：每题 3073 个 token 重新采样全部一致；删减前 KL 都是 0；cache 检查都通过。每题 13.5 分钟，峰值 allocated 约 8.9 GB。
- 3 题平均如下。**只有 3 题，不能下结论**：

| 方法 | KL | NLL 增加 | 首选 token 一致 | 每步耗时 |
|---|---:|---:|---:|---:|
| Full | — | — | — | 35 ms |
| obcache 512→384 | 0.114 | 0.120 | 93.8% | 56 ms |
| beacon_validated 512→384 | 0.115 | 0.119 | 93.8% | 59 ms |
| obcache 1024→768 | 0.063 | 0.070 | 95.6% | 56 ms |
| beacon_validated 1024→768 | 0.063 | 0.069 | 95.6% | 57 ms |

- OBCache 每步比 Full 慢，是因为 Python hook 实现没有优化（第 5.5 节），不是删减本身的开销。报告时要连同显存节省一起说明。

**中期结果（35 题 = 试跑 3 题 + part1 32 题，2026-12-13）**：数字和解释见英文初稿第 6.3 节，100 题跑完后会替换。要点：
- 删减造成的 KL 随删减轮数累积，1024 档约为 512 档的三分之一。
- 补偿没有让预测分布更接近 Full：512 档 KL 反而略高（+1.5%，区间不含 0），1024 档几乎不变。Full 实际 token 的 NLL 略降。所有变化都不到删减本身损失的 4%。
- 补偿每步多花 2–4% 时间。

**全量**：第 0–99 行按上面的设置约需 18.5 小时 GPU。试跑的 3 题沿用，剩下 97 题按每题实际重放步数平均分成三份，每份约 5.9 小时（每份 2 个 4 小时任务）。每个账号同时只能跑 1 个任务，所以三个人用各自的账号并行跑，大约 8 小时完成。

| 份 | 谁跑 | 题数 | 行 |
|---|---|---:|---|
| part1 | A，**已完成**（job 2737903 超时后由 2740675 续跑，12-12 21:41 结束；32 题检查全部通过，重放与原 token 全部一致） | 32 | 1,5,7,11,14,16,19,24,29,30,34,36,38,40,42,43,48,51,54,56,62,65,66,68,70,75,82,85,90,91,95,96 |
| part2 | 其他组员，在跑（12-13） | 33 | 4,8,9,12,13,17,20,21,23,25,27,32,37,44,45,46,47,49,53,57,58,59,60,63,69,73,74,77,78,83,87,92,99 |
| part3 | 其他组员，在跑（12-13） | 32 | 0,2,3,6,10,15,18,22,26,28,31,35,39,41,50,52,55,61,64,71,72,76,79,80,81,84,86,88,93,94,97,98 |

跑 part2 或 part3 的人，在**自己的** Skipjack 账号上：
1. 环境和模型按第 3.1 节准备好。
2. 仓库更新到最新的 main。Full 的结果文件和脚本都在 main 里。
3. 在仓库根目录运行（下面以 part2 为例；part3 把 `part2` 和行号换掉）：

```bash
cd ~/nlpss-obcache && git pull --ff-only && mkdir -p logs
setsid nohup bash scripts/cluster/chain_kl_replay.sh results/q4b_kl_replay_part2 \
  "4,8,9,12,13,17,20,21,23,25,27,32,37,44,45,46,47,49,53,57,58,59,60,63,69,73,74,77,78,83,87,92,99" \
  > logs/chain_kl_part2.log 2>&1 < /dev/null &
tail -3 logs/chain_kl_part2.log            # 看进度；出现 CHAIN_DONE 表示这一份跑完
grep -E "^[0-9]+ steps" logs/kl-replay-*.out | tail   # 每跑完一题打印一行
```

4. 跑完后，把 `results/q4b_kl_replay_part2/` 整个目录（含 `steps/`）交给 A，由 A 合并。

**注意：**
- **请在 Skipjack（A100 MIG 3g.40gb）上跑。** 在别的 GPU 上跑，KL 仍然可以用，但那部分题的每步耗时不能和其他题比；浮点差异还可能让“重新采样与原 token 一致”的检查出现个别不一致。合并脚本会列出这些题，但不会删掉。
- 合并时会核对三份的代码和设置。`run_beacon_math500.py` 在 main 和 A 的集群副本上是两个版本，但 KL 重放用到的部分逐项相同，合并脚本只接受这两个版本。

**合并与分析**（A 做）：

```bash
python scripts/merge_kl_replay.py --shares results/q4b_kl_replay_pilot results/q4b_kl_replay_part1 \
  results/q4b_kl_replay_part2 results/q4b_kl_replay_part3 --expect-rows 0-99 --output results/q4b_kl_replay_r000-099
# B 的准确率记录还在 B 的分支上；B 合并进 main 之前，先按原目录名取出（只读，不改 B 的文件）：
for d in q4b_dev_sample_beacon_validated_b512_all30 q4b_sample_b512_extension_r030-099 q4b_sample_beacon_validated_b1024_all100; do
  mkdir -p /tmp/bacc/$d && git show origin/b/value-compensation-results:results/$d/records.jsonl > /tmp/bacc/$d/records.jsonl; done
B=/tmp/bacc   # B 合并进 main 后改成 B=results
python scripts/analyze_kl_replay.py results/q4b_kl_replay_r000-099 --accuracy \
  obcache_b1024=results/q4b_dev_sample_obcache_b1024_all30/records.jsonl,results/q4b_sample_obcache_b1024_r030-059/records.jsonl,results/q4b_sample_obcache_b1024_r060-099/records.jsonl \
  obcache_b512=results/q4b_diag_level5_sample_full_obcache_b512/records.jsonl,results/q4b_dev_sample_obcache_b512_rest20/records.jsonl,$B/q4b_sample_b512_extension_r030-099/records.jsonl \
  beacon_validated_b512=$B/q4b_dev_sample_beacon_validated_b512_all30/records.jsonl,$B/q4b_sample_b512_extension_r030-099/records.jsonl \
  beacon_validated_b1024=$B/q4b_sample_beacon_validated_b1024_all100/records.jsonl
# 答对与否按团队口径（scripts/compare_baselines.outcome，包括 D 在 results/manual_reviews.json 里的人工判定）；
# 文件里混有多种方法时只取与该组同名的方法。人工判定按结果目录名匹配，所以要保留原目录名。
```

合并脚本会检查：代码和设置一致、没有重复或缺题、每题的内置检查都通过。分析脚本只需要 numpy 和 matplotlib，不需要 GPU。它会输出四张图和 `analysis.md` 里对应的数字：
- KL 随删减轮数的变化；
- 删减后第几步的 KL；
- 补偿减去 OBCache 的逐题差值；
- 每题 KL 和该方法自己答对与否的关系。这是两条不同轨迹之间的逐题关联，不是因果。

所有统计都是先在每题内平均，再在题之间平均。

```bash
# 集群仓库根目录；SMOKE=1 会先跑一次小预算冒烟（输出到 ${OUT}_smoke）
OUT=results/q4b_kl_replay_pilot ROWS=33,67,89 SMOKE=1 sbatch scripts/slurm_kl_replay.sbatch
# 续跑：同一个 OUT，加 RESUME=1（已完成的行会跳过）
# 汇总：python scripts/run_kl_replay.py --model <snapshot> --rows <同上> --full-records <同上> --output <OUT> --summarize-only
```

---

## 6. 下一步与四天分工（12-06 算第 1 天）

### 6.1 下一步（12-07 起）

以下预算方案和分工都是 **A 的建议，待组内确认**。

- **预算**：先在 512→384 下完成核心补偿比较。在这 30 题上，这个预算下 OBCache 与 Full 的差距更大（正确数 21 对 24，Full 答对而 OBCache 截断的有 4 题），留给补偿的改进空间更大。不过这个差距在单种子、30 题上并不显著（配对精确符号检验 p≈0.38）。1024→768 保留为较宽松预算的参考（baseline 已齐全），正式预算见文末待决定事项第 1 条。
- **B**：跑 `beacon_validated`。先跑第 0、3 行小检查，再跑开发集 30 题（命令见第 3.3、3.4 节）。负责 `fit_values` 的拟合部分（第 4.2 节）。
- **C**：跑 `recent` 和 `beacon_always`，同样先跑小检查，再跑开发集（两个配置先后提交）。负责两项核心比较：
  - `recent` 对 `beacon_validated`：两者都做验证，probe 总预算相同（都是 32），只比较 probe 来源；
  - `beacon_always` 对 `beacon_validated`：probe 相同，只比较验证开关。
- **D**：复核第 25 行并写入 `results/manual_reviews.json`（A 不替 D 填写）；对所有结果目录统一评分和复核（同一规则；每条判定只对它对应的那条记录生效）；用 `check_run.py` 验收新目录；汇总统一的结果表。
- **A**：Full 和 OBCache 1024→768 已扩展到第 0–99 行（第 5.1 节）。不重复运行已有 baseline。如果组内决定正式预算不是 512→384 或 1024→768，再补对应的 baseline。支持 B/C 跑通、维护 runner、核对新目录与 baseline 的配置一致；写报告的模型与 baseline 部分（初稿 `reports/A_baseline_writeup.md`）。

### 6.2 四天分工

| 时间 | A | B | C | D |
|---|---|---|---|---|
| 第 1 天 | 交接文档；采样补跑完成、核实、合并出三组 baseline 的 30 题对照并推送 | 装环境；读 `fit_values`；补偿方法小检查（ROWS=0,3，512→384），测速 | 装环境；读 probe 池和接受逻辑；小检查；核对拟合组/验证组互斥、绝对位置正确 | 第 25 行判定；用 `check_run.py` 核对已有目录；报告框架和 Related Work |
| 第 2 天 | 组内定正式预算；协助 B/C 跑通、处理 runner 问题 | `beacon_validated` 开发集 30 题（512→384） | `recent`、`beacon_always` 开发集 30 题（512→384） | 对新目录评分、复核；统一表格 |
| 第 3 天 | 正式预算如果不是 512→384，补齐对应的 baseline；处理 runner 问题 | 正式预算下补跑（如有需要）；有余力做一项小消融（ridge 或 update_states） | 正式预算下补跑（如有需要）；接受率和下一个 query 误差的分析 | 图表、失败案例、统计 |
| 第 4 天 | 写模型/baseline 设置、结果和限制 | 写 Compensation Methods 及结果 | 写 Probe Construction、Validation 及结果 | 统稿、Contributions、引用、提交检查；poster 按实际截止时间安排 |

- 上表中 B、C 的跑题分工是**建议**（每个配置只由一个人跑，避免重复），请组内确认。C 负责的两项核心消融是：`recent` 对 `beacon_validated`（都做验证，probe 总数都是 32），以及 `beacon_always` 对 `beacon_validated`。
- 优先级：先完成同一预算下 Full / OBCache / 三种补偿方法在 30 题上的完整对照；再考虑第二个预算；最后才是消融。正式 100 题、LongBench、第二个模型、大规模调参暂不启动。
- B、C 现在就可以开始：Full、OBCache 512→384、OBCache 1024→768 的采样 30 题结果都已齐全，A 不再重跑。

---

## 7. 对交接 PDF（NLPSS_ABCD_Team_Handoff）的更正

- “push 后通过 PR 交给组员检查”：A 的分支没有走 PR，已于 2026-12-07 直接快进合并到 main。
- D 部分“在 `results/manual_reviews.json` 记录并统一应用”：评分**规则**统一适用，但每条人工判定只对它对应的那一条记录生效（同一结果目录、同一题、同一方法），不会自动套用到其他方法、预算或种子上（第 5.3 节）。
- C 部分 recent-only 对 historical+recent 的比较：代码里的 `recent` 方法本来就做验证，所以与之对比的应是 `beacon_validated`。两者 probe 总数都是 32，满足“相同验证开关、相同 probe 总预算”。目前没有“recent + 不验证”这个组合。
- “已完成：greedy 下 Full/OBCache 各 30 题”：其中 OBCache 是 512→384 预算。1024→768 的 greedy 只做过 3 题 smoke；采样 30 题已于 12-06 完成。
- 补充：sbatch 默认 `MAX_NEW=8192`、`DECODING=greedy`，都不是组内设置，必须显式传（第 2.1 节）。

## 待组内决定的事项

1. 正式预算：512→384、1024→768，还是两个都用；要不要加 2048→1536。依据是 Full 和 OBCache 之间是否有可测出的差距，不是“哪个掉分多”。采样 30 题的结果（第 5.4 节）：Full 24（另有 1 题待复核）、512→384 21、1024→768 24（答对题数）；1024→768 的总数与 Full 持平，但失败的题目不同。A 的建议：先用 512→384 做核心补偿比较，1024→768 作为宽松预算参考（第 6.1 节）。
2. 种子数：维持单种子（42+行号），还是在时间允许时加第二个种子。
3. 正式评估题集：只用开发集 30 题（结论标为探索性），还是用第 0–99 行（Full 和 1024→768 已跑完；第 30–99 行在看结果前固定、没调过参）。用 100 题的话，512→384 和三种补偿方法也要补跑第 30–99 行，每种方法大约多 2–3 个 4 小时任务。
4. `max_new_tokens=16384` 是否保持不变。
5. 第 25 行这类多个 `\boxed` 的判定规则（D）。
6. B、C 的跑题分工是否按第 6.1 节的建议执行（B：`beacon_validated`；C：`recent`、`beacon_always`）；是否做 ridge / update_states 消融。
7. B、C 的 PR 什么时候开、由谁审（A 的部分已直接合并进 main）。
8. 计时用的运行是否关闭 future diagnostics（`RUNNER_ARGS="--no-future-diagnostics"`）。如果关闭，下一个 query 上的误差就没有了，需要另跑一次。
9. next-token KL 重放（第 5.6 节）：
   - 第 0–99 行全量：part1 已完成（A），part2、part3 由其他组员在跑（第 5.6 节）；
   - 主指标定为 KL、NLL 增加作为辅助指标，要在看全量结果之前确认；
   - 要不要加 C 的 `recent`、`beacon_always`；
   - 要不要另算答案 token 的 NLL（需要重放到结尾，耗时明显增加）；
   - 要不要再加一个简单的删减 baseline（比如只保留最近 token），用于成本比较。
