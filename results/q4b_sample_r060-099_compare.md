# Baseline 逐题比较

共同题目 40 / 全部 40；来源目录：results/q4b_sample_full_r060-099, results/q4b_sample_obcache_b1024_r060-099

## 汇总（仅共同题目）

预算内正确率 = 正确 / 全部题数（分母固定）；错误答案、截断无答案、未截断无答案分开统计。
人工复核：已应用 0 条判定（results/manual_reviews.json）；未判定的条目保持待复核。

|方法|解码|n|正确|错误答案|截断无答案|未截断无答案|其他待复核|预算内正确率|触发删除题数|cache 检查通过|平均生成 token|总耗时 min|平均速度 tok/s|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Full/sample|sample|40|37|0|1|0|2|0.925|0/40|40/40|4437|116.4|25.4|
|obcache(1024->768)/sample|sample|40|33|1|6|0|0|0.825|40/40|40/40|5786|214.3|18.0|

## 逐题

|行|unique_id|Full/sample 状态|Full/sample token|Full/sample 删除轮|Full/sample s|obcache(1024->768)/sample 状态|obcache(1024->768)/sample token|obcache(1024->768)/sample 删除轮|obcache(1024->768)/sample s|
|---|---|---|---|---|---|---|---|---|---|
|60|test/intermediate_algebra/956.json|正确|6474|0|237|错误答案|11502|41|627|
|61|test/intermediate_algebra/1247.json|正确|3948|0|140|正确|6672|23|363|
|62|test/precalculus/675.json|正确|5646|0|202|正确|8634|30|468|
|63|test/intermediate_algebra/279.json|正确|3947|0|137|正确|10532|38|571|
|64|test/precalculus/1146.json|正确|4898|0|173|正确|10248|37|557|
|65|test/prealgebra/1747.json|正确|1495|0|51|正确|1438|2|78|
|66|test/algebra/2046.json|正确|1848|0|64|正确|1819|4|99|
|67|test/prealgebra/1233.json|正确|3453|0|122|正确|3273|9|177|
|68|test/precalculus/1313.json|正确|5399|0|194|正确|5138|17|277|
|69|test/intermediate_algebra/207.json|正确|8507|0|336|正确|4174|13|225|
|70|test/number_theory/46.json|正确|2019|0|72|正确|2497|6|135|
|71|test/number_theory/516.json|正确|10380|0|435|截断无答案|16384|60|880|
|72|test/geometry/456.json|正确|1536|0|53|正确|1550|3|83|
|73|test/algebra/2253.json|正确|1956|0|67|正确|1663|3|89|
|74|test/precalculus/24313.json|正确|2374|0|82|正确|1757|3|94|
|75|test/counting_and_probability/1114.json|正确|3221|0|111|正确|5678|19|306|
|76|test/intermediate_algebra/623.json|正确|2648|0|91|正确|3738|11|204|
|77|test/algebra/1004.json|正确|1027|0|35|正确|1027|1|56|
|78|test/intermediate_algebra/47.json|正确|3366|0|116|正确|4236|13|229|
|79|test/prealgebra/192.json|正确|1365|0|47|正确|1355|2|73|
|80|test/intermediate_algebra/1849.json|其他待复核|11876|0|527|截断无答案|16384|60|886|
|81|test/algebra/1035.json|正确|2505|0|86|正确|2431|6|131|
|82|test/algebra/2700.json|正确|7683|0|290|截断无答案|16384|60|886|
|83|test/intermediate_algebra/2046.json|正确|6013|0|214|正确|6110|20|331|
|84|test/algebra/893.json|正确|2800|0|96|正确|3382|10|182|
|85|test/geometry/353.json|正确|1466|0|50|正确|1568|3|84|
|86|test/prealgebra/307.json|正确|1100|0|38|正确|1100|1|59|
|87|test/algebra/567.json|正确|2276|0|78|正确|2590|7|139|
|88|test/algebra/892.json|正确|9216|0|369|截断无答案|16384|60|905|
|89|test/number_theory/357.json|正确|3103|0|107|正确|4722|15|279|
|90|test/prealgebra/1761.json|正确|1309|0|45|正确|1309|2|77|
|91|test/algebra/2023.json|正确|4858|0|168|正确|3493|10|207|
|92|test/counting_and_probability/377.json|正确|5031|0|175|正确|3978|12|236|
|93|test/algebra/873.json|正确|2027|0|69|正确|1956|4|115|
|94|test/prealgebra/1646.json|其他待复核|13928|0|678|截断无答案|16384|60|976|
|95|test/precalculus/34.json|正确|2331|0|83|正确|2046|4|120|
|96|test/intermediate_algebra/662.json|截断无答案|16384|0|863|截断无答案|16384|60|973|
|97|test/prealgebra/105.json|正确|2045|0|72|正确|1880|4|111|
|98|test/prealgebra/1924.json|正确|1302|0|46|正确|1302|2|77|
|99|test/precalculus/1300.json|正确|4706|0|167|正确|8331|29|495|

## 与第一列方法相比状态不同的题目

- obcache(1024->768)/sample：6 题
  - 行 60 test/intermediate_algebra/956.json：正确 → 错误答案
  - 行 71 test/number_theory/516.json：正确 → 截断无答案
  - 行 80 test/intermediate_algebra/1849.json：其他待复核 → 截断无答案
  - 行 82 test/algebra/2700.json：正确 → 截断无答案
  - 行 88 test/algebra/892.json：正确 → 截断无答案
  - 行 94 test/prealgebra/1646.json：其他待复核 → 截断无答案

## 补充分析：仅限触发删除的题目

主结果以上方全部题目为准。这里对每种压缩方法，只统计它实际触发删除的题目，并给出各方法在同一批题目上的正确数。

- 以 obcache(1024->768)/sample 触发删除的 40 题为准：Full/sample 37/40；obcache(1024->768)/sample 33/40
