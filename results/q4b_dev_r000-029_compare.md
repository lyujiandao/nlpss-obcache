# Baseline 逐题比较（greedy 解码，开发集 MATH-500 第 0–29 行）

> **解码说明**：本轮 runner 对每一步 logits 取 argmax，属于 greedy 解码，没有使用模型 generation_config 中的采样设置。Qwen3 官方提醒，thinking 模式下 greedy 解码可能导致性能下降和无限重复，因此下文观察到的循环不能全部归因于 cache 压缩。

共同题目 30 / 全部 30；来源目录：results/q4b_dev_r000-029_full, results/q4b_dev_r000-029_obcache_b512

## 汇总（仅共同题目）

预算内正确率 = 正确 / 全部题数（分母固定）；错误答案、截断无答案、未截断无答案分开统计。

|方法|解码|n|正确|错误答案|截断无答案|未截断无答案|其他待复核|预算内正确率|cache 检查通过|平均生成 token|总耗时 min|平均速度 tok/s|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Full|greedy|30|27|0|3|0|0|0.900|30/30|5240|105.5|24.8|
|obcache(512->384)|greedy|30|21|0|9|0|0|0.700|30/30|7395|207.5|17.8|

## 逐题

|行|unique_id|Full 状态|Full token|Full 删除轮|Full s|obcache(512->384) 状态|obcache(512->384) token|obcache(512->384) 删除轮|obcache(512->384) s|
|---|---|---|---|---|---|---|---|---|---|
|0|test/precalculus/807.json|正确|1809|0|60|正确|1486|8|83|
|1|test/intermediate_algebra/1994.json|正确|5489|0|188|正确|6172|45|347|
|2|test/algebra/2584.json|正确|2813|0|92|正确|5034|36|284|
|3|test/number_theory/572.json|正确|2296|0|76|正确|1443|8|82|
|4|test/algebra/1349.json|正确|4279|0|143|正确|5866|42|332|
|5|test/prealgebra/1622.json|正确|3423|0|112|正确|3685|25|205|
|6|test/number_theory/515.json|正确|3710|0|123|正确|4506|32|250|
|7|test/precalculus/927.json|正确|3651|0|120|正确|3616|25|202|
|8|test/algebra/2036.json|正确|1867|0|61|正确|1507|8|86|
|9|test/prealgebra/1139.json|截断无答案|16384|0|849|截断无答案|16384|124|927|
|10|test/number_theory/1032.json|正确|7806|0|287|截断无答案|16384|124|913|
|11|test/intermediate_algebra/1197.json|正确|9438|0|377|截断无答案|16384|124|937|
|12|test/number_theory/737.json|正确|3956|0|133|正确|4965|35|283|
|13|test/geometry/248.json|正确|1298|0|44|正确|2125|13|121|
|14|test/precalculus/1303.json|正确|2319|0|78|正确|3641|25|207|
|15|test/precalculus/990.json|正确|4194|0|141|截断无答案|16384|124|931|
|16|test/intermediate_algebra/134.json|正确|3672|0|123|正确|4977|35|283|
|17|test/precalculus/1199.json|正确|5328|0|184|截断无答案|16384|124|930|
|18|test/geometry/434.json|截断无答案|16384|0|856|截断无答案|16384|124|918|
|19|test/intermediate_algebra/1000.json|正确|3953|0|133|正确|9475|71|538|
|20|test/algebra/1098.json|正确|2923|0|98|正确|1335|7|76|
|21|test/intermediate_algebra/607.json|正确|8041|0|304|截断无答案|16384|124|918|
|22|test/algebra/1837.json|正确|6939|0|253|正确|3687|25|202|
|23|test/algebra/2193.json|正确|2323|0|78|正确|3128|21|171|
|24|test/algebra/2427.json|正确|3682|0|122|正确|2824|19|155|
|25|test/intermediate_algebra/1388.json|正确|7487|0|275|截断无答案|16384|124|897|
|26|test/counting_and_probability/525.json|截断无答案|16384|0|847|截断无答案|16384|124|898|
|27|test/prealgebra/1840.json|正确|1879|0|62|正确|1543|9|84|
|28|test/precalculus/779.json|正确|1874|0|62|正确|1739|10|95|
|29|test/counting_and_probability/666.json|正确|1606|0|53|正确|1641|9|90|

## 与第一列方法相比状态不同的题目

- obcache(512->384)：6 题
  - 行 10 test/number_theory/1032.json：正确 → 截断无答案
  - 行 11 test/intermediate_algebra/1197.json：正确 → 截断无答案
  - 行 15 test/precalculus/990.json：正确 → 截断无答案
  - 行 17 test/precalculus/1199.json：正确 → 截断无答案
  - 行 21 test/intermediate_algebra/607.json：正确 → 截断无答案
  - 行 25 test/intermediate_algebra/1388.json：正确 → 截断无答案

## 人工检查（截断输出）

设置：Qwen3-4B（FP16、eager attention），**greedy 解码**，开启 thinking，`max_new_tokens=16384`。Full 对应 job 2558917；OBCache 只限制生成 KV，题目 KV 全部保留，预算为 512→384，对应 job 2560564。

- 两种方法在本轮 30 题中都没有出现错误最终答案。所有未成功的题都是写满 16384 token 时仍没有结束 thinking，因此没有最终答案。按固定分母计算，它们都记为预算内未成功。这只是本轮样本中的观察，不能推广为“删除 KV 不会导致错误答案”。
- 两种方法都截断的有 3 题：
  - 行 9：Full 重复同一段推理；OBCache 最后一直输出 "124, 124, …"。
  - 行 18：依赖 Asymptote 图的几何题。
  - 行 26：推理很长，仍在反复验算。
- OBCache 额外截断 6 题（行 10、11、15、17、21、25）。这些题在 Full 下都在 4194–9438 token 内答对。
  - 行 15 出现逐字循环。
  - 其余 5 题没有逐字重复，但一直在反复重算，没有收敛。
- 平均生成长度：Full 5240，OBCache 7395（+41%）。
- **结论边界**：在本轮设置下，压缩伴随更多截断和更长生成。原因可能是压缩丢失了中间推理信息，导致模型重复推导，但这只是待检验的假设。greedy 解码本身也会造成循环，需要用采样解码做对照诊断。
