# Skipjack 集群辅助脚本（A 部分）

这些脚本都在**登录节点**上运行，不使用 GPU，用来提交、接力、续跑和查看 `scripts/slurm_math500_baseline.sbatch` 任务。运行前先把它们复制到集群仓库的 `logs/` 目录（脚本里的路径按 `~/nlpss-obcache/logs/` 编写），然后从仓库根目录执行。

| 脚本 | 用途 |
|---|---|
| `progress.sh JOBID` | 打印任务状态和每道题的结果行 |
| `status_chain.sh` | 打印最新接力日志，以及当前任务的进度 |
| `chain_resume.sh JOBID OUT N VAR=...` | 等待某个任务结束；如果超时且记录不足 N 条，就用 `RESUME=1` 重新提交 |
| `chain_dev.sh` | **记录用**：greedy 开发集 Full → OBCache 512 的接力脚本（job 2558917 → 2560564） |
| `submit_diag.sh` | **记录用**：采样诊断任务的提交方式（job 2567747） |
| `chain_sample.sh` | **记录用**：采样开发集的三阶段补跑（Full 20 题 → OBCache 512 20 题 → OBCache 1024 30 题） |
| `chain_r030-059.sh` | **记录用**：Full → OBCache 1024 在第 30–59 行（job 2627961、2628704）；512 阶段已取消，第二版接管了已在跑的 Full 任务 |
| `chain_r060-099.sh` | **记录用**：Full → OBCache 1024 在第 60–99 行（job 2635665、2636614） |
| `chain_kl_replay.sh OUT ROWS` | next-token KL 重放（`scripts/slurm_kl_replay.sbatch`）的一份题目：提交，4 小时到点后用 `RESUME=1` 续跑，直到每行都有记录。可以直接在 `scripts/cluster/` 下运行（见交接文档第 5.6 节） |
| `resume_test.sh` / `sampling_test.sh` / `filter_test.sh` | 在登录节点上用 CPU 和 Qwen3-0.6B 做的逻辑检查，分别检查续跑、采样可复现性和 top-k/top-p 过滤 |

后台启动接力脚本：`setsid nohup bash logs/chain_xxx.sh > logs/chain_xxx.log 2>&1 < /dev/null &`

集群限制（2026-12）：`interactive_gpu` 只提供 `gpu:3g.40gb`，`MaxMemPerCPU=2000M`，每个任务最长 4 小时，**每个用户同时只能提交 1 个任务**。
