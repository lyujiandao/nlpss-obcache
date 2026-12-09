# Baseline 逐题比较

共同题目 30 / 全部 30；来源目录：results/q4b_sample_full_r030-059, results/q4b_sample_obcache_b1024_r030-059

## 汇总（仅共同题目）

预算内正确率 = 正确 / 全部题数（分母固定）；错误答案、截断无答案、未截断无答案分开统计。
人工复核：已应用 0 条判定（results/manual_reviews.json）；未判定的条目保持待复核。

|方法|解码|n|正确|错误答案|截断无答案|未截断无答案|其他待复核|预算内正确率|触发删除题数|cache 检查通过|平均生成 token|总耗时 min|平均速度 tok/s|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Full/sample|sample|30|28|0|1|0|1|0.933|0/30|30/30|3728|72.7|25.6|
|obcache(1024->768)/sample|sample|30|27|0|3|0|0|0.900|30/30|30/30|4257|117.2|18.2|

## 逐题

|行|unique_id|Full/sample 状态|Full/sample token|Full/sample 删除轮|Full/sample s|obcache(1024->768)/sample 状态|obcache(1024->768)/sample token|obcache(1024->768)/sample 删除轮|obcache(1024->768)/sample s|
|---|---|---|---|---|---|---|---|---|---|
|30|test/number_theory/864.json|正确|3744|0|123|正确|4204|13|233|
|31|test/prealgebra/1302.json|正确|1621|0|53|正确|1740|3|96|
|32|test/counting_and_probability/134.json|截断无答案|16384|0|852|截断无答案|16384|60|902|
|33|test/algebra/1072.json|正确|3406|0|111|正确|3267|9|178|
|34|test/counting_and_probability/119.json|正确|2720|0|88|正确|5410|18|295|
|35|test/number_theory/627.json|正确|3409|0|111|正确|5212|17|285|
|36|test/intermediate_algebra/428.json|其他待复核|6984|0|251|截断无答案|16384|60|907|
|37|test/geometry/967.json|正确|3521|0|114|正确|1955|4|108|
|38|test/algebra/24.json|正确|1320|0|43|正确|1320|2|73|
|39|test/number_theory/45.json|正确|1952|0|63|正确|1925|4|106|
|40|test/prealgebra/930.json|正确|2557|0|83|正确|3099|9|170|
|41|test/geometry/627.json|正确|7822|0|290|正确|7564|26|413|
|42|test/algebra/2214.json|正确|1538|0|50|正确|1817|4|100|
|43|test/intermediate_algebra/1454.json|正确|14407|0|698|截断无答案|16384|60|907|
|44|test/prealgebra/1558.json|正确|2624|0|84|正确|2364|6|131|
|45|test/geometry/178.json|正确|2665|0|88|正确|1822|4|101|
|46|test/precalculus/285.json|正确|5657|0|204|正确|6016|20|332|
|47|test/algebra/305.json|正确|2018|0|71|正确|2001|4|110|
|48|test/algebra/1265.json|正确|1857|0|66|正确|1895|4|103|
|49|test/prealgebra/1388.json|正确|1847|0|65|正确|1855|4|102|
|50|test/number_theory/1055.json|正确|4099|0|144|正确|4609|15|254|
|51|test/intermediate_algebra/1217.json|正确|3529|0|125|正确|3448|10|190|
|52|test/prealgebra/951.json|正确|2566|0|90|正确|3149|9|174|
|53|test/precalculus/1105.json|正确|1466|0|51|正确|1500|2|83|
|54|test/prealgebra/572.json|正确|1262|0|45|正确|1271|1|70|
|55|test/algebra/187.json|正确|2923|0|105|正确|2852|8|158|
|56|test/algebra/769.json|正确|1958|0|72|正确|2301|5|127|
|57|test/intermediate_algebra/1168.json|正确|1539|0|57|正确|1534|2|84|
|58|test/algebra/722.json|正确|2592|0|93|正确|2684|7|146|
|59|test/prealgebra/1247.json|正确|1858|0|67|正确|1734|3|94|

## 与第一列方法相比状态不同的题目

- obcache(1024->768)/sample：2 题
  - 行 36 test/intermediate_algebra/428.json：其他待复核 → 截断无答案
  - 行 43 test/intermediate_algebra/1454.json：正确 → 截断无答案

## 补充分析：仅限触发删除的题目

主结果以上方全部题目为准。这里对每种压缩方法，只统计它实际触发删除的题目，并给出各方法在同一批题目上的正确数。

- 以 obcache(1024->768)/sample 触发删除的 30 题为准：Full/sample 28/30；obcache(1024->768)/sample 27/30
