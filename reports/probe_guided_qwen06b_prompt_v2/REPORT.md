# 提示词与判分筛查更新后的复验

## 变更

提示词在题目前后明确要求最终单独一行 FINAL: <integer>，不带单位、Markdown 或其他尾随内容。所有方案使用相同新提示。

新增 evaluation/answer_screening.py，统一识别 FINAL、Final Answer、boxed、明确答案句及仅整数输出；对未识别、多个答案冲突、格式未完整解析、达到生成长度上限的输出标记待复核，correct=null，不静默计为答错。

模型输出结束后逐条筛查；finalize_prompt_v2.py 还会在整轮结束后统一重新筛查，再读取显式复核记录。存在未解决项时不发布确定正确率，而给出上下界。

15 项解析回归检查通过。旧 104 条输出重新检查可识别全部 8 条正确答案，并将 4 条无受支持明确答案标记待复核。复核规则预先确定为：末尾有明确完成的最终答案时采用该答案，前面的候选不自动覆盖它；若末尾未完成或内容自相矛盾无法确定最终值，则记录生成未给出确定答案。复核不通过参考答案反推模型想答什么。

## 本轮设置

与之前相同的本地 Qwen3-0.6B、8 道合成算术题、13 种配置，共 104 次生成，保留率 25%/50%/75%，贪心解码、96 token 上限。未覆盖旧结果。补偿算法及参数保持不变。

新提示词比旧提示词长，缓存长度、选中的 KV 和探针位置都会改变，因此新旧差异是提示词整体变化的结果，不能解释为补偿算法改进。

## 复核与结果

自动标记 72 条，已逐条复核 72 条，未解决 0 条。完整原文、筛查原因和复核判断分别保存在 final_records.jsonl、final_screening.json、review_decisions.json。

|方法|保留率|旧正确率|新正确率|新待复核|严格末行|
|---|---|---|---|---|---|
|full|1.0|1.000|0.875|0|8/8|
|history_always|0.25|0.000|0.000|0|3/8|
|history_always|0.5|0.000|0.000|0|5/8|
|history_always|0.75|0.000|0.000|0|4/8|
|history_validated|0.25|0.000|0.000|0|2/8|
|history_validated|0.5|0.000|0.000|0|6/8|
|history_validated|0.75|0.000|0.000|0|5/8|
|obcache|0.25|0.000|0.000|0|4/8|
|obcache|0.5|0.000|0.000|0|7/8|
|obcache|0.75|0.000|0.000|0|6/8|
|recent|0.25|0.000|0.000|0|0/8|
|recent|0.5|0.000|0.000|0|4/8|
|recent|0.75|0.000|0.000|0|3/8|

## 重新分析

完整缓存 7/8；全部压缩配置合计 0/96。

72 条自动标记是保守的复核提醒，不代表同样数量的答错或漏判。比如题目 0 的完整缓存先写 FINAL: 3，末尾算出 29 并写 FINAL: 29；筛查发现冲突后暂停自动判分，复核根据明确的末尾答案记为正确。

新提示没有改善本次压缩正确率。完整缓存从 8/8 变为 7/8：题目 6 明确写出 150−13=25、FINAL: 25，正确答案应为 137，这是实际计算错误，不是格式提取错误。因提示词和输入长度同时变化，不应把这一差异解释成补偿算法退化或提升。

格式合规与答案正确是两件事。本轮同时报告严格末行合规率和按内容判定的正确率。未严格遵守 FINAL 格式但有明确、无冲突答案的输出仍可正常判分；模糊或截断项先进入复核队列。

本轮只能用于分析提示与判分可靠性，以及相同新提示下各压缩方法的表现。样本只有 8 题，不是 MATH-500，尚不能建立方法的泛化收益。若压缩仍答错，应继续检查输入 token 的保留情况、位置与缓存生成实现；仅根据输出不能确定根因。

## 文件

新增/修改代码：evaluation/answer_screening.py、scripts/check_answer_screening.py、scripts/run_probe_pilot.py、scripts/finalize_prompt_v2.py、scripts/record_prompt_v2_reviews.py、scripts/render_prompt_v2_report.py。原始 run_probe_pilot.sh 固定传 --prompt-version v1，保留旧提示词复现入口；新提示使用 --prompt-version v2。

results/probe_guided_qwen06b_prompt_v2/ 中保留 config.json、tasks.json、records.jsonl、run.log；最终判分以 final_records.jsonl 与 final_summary.json 为准。review_decisions.json 记录逐条复核，不改写原始输出，也未为格式失败项重新生成答案。