# Baseline 逐题比较

共同题目 100 / 全部 100；来源目录：results/q4b_diag_level5_sample_full_obcache_b512+results/q4b_dev_sample_full_rest20+results/q4b_sample_full_r030-059+results/q4b_sample_full_r060-099@full, results/q4b_dev_sample_obcache_b1024_all30+results/q4b_sample_obcache_b1024_r030-059+results/q4b_sample_obcache_b1024_r060-099

## 汇总（仅共同题目）

预算内正确率 = 正确 / 全部题数（分母固定）；错误答案、截断无答案、未截断无答案分开统计。
人工复核：已应用 0 条判定（results/manual_reviews.json）；未判定的条目保持待复核。

|方法|解码|n|正确|错误答案|截断无答案|未截断无答案|其他待复核|预算内正确率|触发删除题数|cache 检查通过|平均生成 token|总耗时 min|平均速度 tok/s|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Full/sample|sample|100|89|1|6|0|4|0.890|0/100|100/100|4460|300.8|24.7|
|obcache(1024->768)/sample|sample|100|84|1|15|0|0|0.840|100/100|100/100|5434|498.8|18.2|

## 逐题

|行|unique_id|Full/sample 状态|Full/sample token|Full/sample 删除轮|Full/sample s|obcache(1024->768)/sample 状态|obcache(1024->768)/sample token|obcache(1024->768)/sample 删除轮|obcache(1024->768)/sample s|
|---|---|---|---|---|---|---|---|---|---|
|0|test/precalculus/807.json|正确|1979|0|68|正确|1629|3|89|
|1|test/intermediate_algebra/1994.json|正确|5697|0|206|正确|8371|29|458|
|2|test/algebra/2584.json|正确|1675|0|57|正确|1686|3|92|
|3|test/number_theory/572.json|正确|2231|0|76|正确|2257|5|125|
|4|test/algebra/1349.json|正确|3489|0|120|正确|4431|14|261|
|5|test/prealgebra/1622.json|正确|2610|0|90|正确|2193|5|119|
|6|test/number_theory/515.json|正确|3175|0|109|正确|3227|9|175|
|7|test/precalculus/927.json|截断无答案|16384|0|858|正确|5508|18|304|
|8|test/algebra/2036.json|正确|1483|0|52|正确|1507|2|82|
|9|test/prealgebra/1139.json|截断无答案|16384|0|866|截断无答案|16384|60|888|
|10|test/number_theory/1032.json|正确|6610|0|244|正确|7444|26|408|
|11|test/intermediate_algebra/1197.json|错误答案|7320|0|276|截断无答案|16384|60|892|
|12|test/number_theory/737.json|正确|3598|0|125|正确|5069|16|282|
|13|test/geometry/248.json|正确|1032|0|36|正确|1032|1|55|
|14|test/precalculus/1303.json|正确|2184|0|77|正确|1914|4|103|
|15|test/precalculus/990.json|正确|4122|0|144|正确|4764|15|256|
|16|test/intermediate_algebra/134.json|正确|3437|0|121|正确|3730|11|200|
|17|test/precalculus/1199.json|正确|5524|0|199|截断无答案|16384|60|893|
|18|test/geometry/434.json|截断无答案|16384|0|865|截断无答案|16384|60|877|
|19|test/intermediate_algebra/1000.json|正确|6058|0|222|正确|7024|24|377|
|20|test/algebra/1098.json|正确|1281|0|45|正确|1257|1|67|
|21|test/intermediate_algebra/607.json|正确|4797|0|170|截断无答案|16384|60|879|
|22|test/algebra/1837.json|正确|5525|0|197|正确|3844|12|206|
|23|test/algebra/2193.json|正确|2206|0|77|正确|2007|4|108|
|24|test/algebra/2427.json|正确|3822|0|133|正确|3800|11|205|
|25|test/intermediate_algebra/1388.json|其他待复核|6077|0|220|正确|7983|28|439|
|26|test/counting_and_probability/525.json|截断无答案|16384|0|861|截断无答案|16384|60|906|
|27|test/prealgebra/1840.json|正确|1426|0|50|正确|1574|3|87|
|28|test/precalculus/779.json|正确|1473|0|52|正确|1785|3|98|
|29|test/counting_and_probability/666.json|正确|2333|0|82|正确|1879|4|104|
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

- obcache(1024->768)/sample：13 题
  - 行 7 test/precalculus/927.json：截断无答案 → 正确
  - 行 11 test/intermediate_algebra/1197.json：错误答案 → 截断无答案
  - 行 17 test/precalculus/1199.json：正确 → 截断无答案
  - 行 21 test/intermediate_algebra/607.json：正确 → 截断无答案
  - 行 25 test/intermediate_algebra/1388.json：其他待复核 → 正确
  - 行 36 test/intermediate_algebra/428.json：其他待复核 → 截断无答案
  - 行 43 test/intermediate_algebra/1454.json：正确 → 截断无答案
  - 行 60 test/intermediate_algebra/956.json：正确 → 错误答案
  - 行 71 test/number_theory/516.json：正确 → 截断无答案
  - 行 80 test/intermediate_algebra/1849.json：其他待复核 → 截断无答案
  - 行 82 test/algebra/2700.json：正确 → 截断无答案
  - 行 88 test/algebra/892.json：正确 → 截断无答案
  - 行 94 test/prealgebra/1646.json：其他待复核 → 截断无答案

## 补充分析：仅限触发删除的题目

主结果以上方全部题目为准。这里对每种压缩方法，只统计它实际触发删除的题目，并给出各方法在同一批题目上的正确数。

- 以 obcache(1024->768)/sample 触发删除的 100 题为准：Full/sample 89/100；obcache(1024->768)/sample 84/100
