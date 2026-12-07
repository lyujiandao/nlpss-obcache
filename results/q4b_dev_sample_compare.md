# Baseline 逐题比较

共同题目 30 / 全部 30；来源目录：results/q4b_diag_level5_sample_full_obcache_b512+results/q4b_dev_sample_full_rest20@full, results/q4b_diag_level5_sample_full_obcache_b512+results/q4b_dev_sample_obcache_b512_rest20@obcache, results/q4b_dev_sample_obcache_b1024_all30

## 汇总（仅共同题目）

预算内正确率 = 正确 / 全部题数（分母固定）；错误答案、截断无答案、未截断无答案分开统计。
人工复核：已应用 0 条判定（results/manual_reviews.json）；未判定的条目保持待复核。

|方法|解码|n|正确|错误答案|截断无答案|未截断无答案|其他待复核|预算内正确率|触发删除题数|cache 检查通过|平均生成 token|总耗时 min|平均速度 tok/s|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Full/sample|sample|30|24|1|4|0|1|0.800|0/30|30/30|5223|111.7|23.4|
|obcache(512->384)/sample|sample|30|21|0|9|0|0|0.700|30/30|30/30|7433|208.1|17.9|
|obcache(1024->768)/sample|sample|30|24|0|6|0|0|0.800|30/30|30/30|6141|167.2|18.4|

## 逐题

|行|unique_id|Full/sample 状态|Full/sample token|Full/sample 删除轮|Full/sample s|obcache(512->384)/sample 状态|obcache(512->384)/sample token|obcache(512->384)/sample 删除轮|obcache(512->384)/sample s|obcache(1024->768)/sample 状态|obcache(1024->768)/sample token|obcache(1024->768)/sample 删除轮|obcache(1024->768)/sample s|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|test/precalculus/807.json|正确|1979|0|68|正确|2080|13|115|正确|1629|3|89|
|1|test/intermediate_algebra/1994.json|正确|5697|0|206|正确|5031|36|285|正确|8371|29|458|
|2|test/algebra/2584.json|正确|1675|0|57|正确|3930|27|218|正确|1686|3|92|
|3|test/number_theory/572.json|正确|2231|0|76|正确|2208|14|121|正确|2257|5|125|
|4|test/algebra/1349.json|正确|3489|0|120|正确|4030|28|222|正确|4431|14|261|
|5|test/prealgebra/1622.json|正确|2610|0|90|正确|3737|26|207|正确|2193|5|119|
|6|test/number_theory/515.json|正确|3175|0|109|正确|4437|31|246|正确|3227|9|175|
|7|test/precalculus/927.json|截断无答案|16384|0|858|正确|5828|42|320|正确|5508|18|304|
|8|test/algebra/2036.json|正确|1483|0|52|正确|1138|5|62|正确|1507|2|82|
|9|test/prealgebra/1139.json|截断无答案|16384|0|866|截断无答案|16384|124|931|截断无答案|16384|60|888|
|10|test/number_theory/1032.json|正确|6610|0|244|截断无答案|16384|124|899|正确|7444|26|408|
|11|test/intermediate_algebra/1197.json|错误答案|7320|0|276|截断无答案|16384|124|926|截断无答案|16384|60|892|
|12|test/number_theory/737.json|正确|3598|0|125|正确|4510|32|255|正确|5069|16|282|
|13|test/geometry/248.json|正确|1032|0|36|正确|1158|6|63|正确|1032|1|55|
|14|test/precalculus/1303.json|正确|2184|0|77|正确|2556|16|140|正确|1914|4|103|
|15|test/precalculus/990.json|正确|4122|0|144|截断无答案|16384|124|927|正确|4764|15|256|
|16|test/intermediate_algebra/134.json|正确|3437|0|121|正确|3201|22|176|正确|3730|11|200|
|17|test/precalculus/1199.json|正确|5524|0|199|截断无答案|16384|124|901|截断无答案|16384|60|893|
|18|test/geometry/434.json|截断无答案|16384|0|865|截断无答案|16384|124|900|截断无答案|16384|60|877|
|19|test/intermediate_algebra/1000.json|正确|6058|0|222|正确|11706|88|673|正确|7024|24|377|
|20|test/algebra/1098.json|正确|1281|0|45|正确|1310|7|71|正确|1257|1|67|
|21|test/intermediate_algebra/607.json|正确|4797|0|170|截断无答案|16384|124|899|截断无答案|16384|60|879|
|22|test/algebra/1837.json|正确|5525|0|197|正确|3175|21|179|正确|3844|12|206|
|23|test/algebra/2193.json|正确|2206|0|77|正确|2126|13|120|正确|2007|4|108|
|24|test/algebra/2427.json|正确|3822|0|133|正确|7811|58|443|正确|3800|11|205|
|25|test/intermediate_algebra/1388.json|其他待复核|6077|0|220|截断无答案|16384|124|927|正确|7983|28|439|
|26|test/counting_and_probability/525.json|截断无答案|16384|0|861|截断无答案|16384|124|953|截断无答案|16384|60|906|
|27|test/prealgebra/1840.json|正确|1426|0|50|正确|1579|9|86|正确|1574|3|87|
|28|test/precalculus/779.json|正确|1473|0|52|正确|1741|10|95|正确|1785|3|98|
|29|test/counting_and_probability/666.json|正确|2333|0|82|正确|2237|14|122|正确|1879|4|104|

## 与第一列方法相比状态不同的题目

- obcache(512->384)/sample：7 题
  - 行 7 test/precalculus/927.json：截断无答案 → 正确
  - 行 10 test/number_theory/1032.json：正确 → 截断无答案
  - 行 11 test/intermediate_algebra/1197.json：错误答案 → 截断无答案
  - 行 15 test/precalculus/990.json：正确 → 截断无答案
  - 行 17 test/precalculus/1199.json：正确 → 截断无答案
  - 行 21 test/intermediate_algebra/607.json：正确 → 截断无答案
  - 行 25 test/intermediate_algebra/1388.json：其他待复核 → 截断无答案
- obcache(1024->768)/sample：5 题
  - 行 7 test/precalculus/927.json：截断无答案 → 正确
  - 行 11 test/intermediate_algebra/1197.json：错误答案 → 截断无答案
  - 行 17 test/precalculus/1199.json：正确 → 截断无答案
  - 行 21 test/intermediate_algebra/607.json：正确 → 截断无答案
  - 行 25 test/intermediate_algebra/1388.json：其他待复核 → 正确

## 补充分析：仅限触发删除的题目

主结果以上方全部题目为准。这里对每种压缩方法，只统计它实际触发删除的题目，并给出各方法在同一批题目上的正确数。

- 以 obcache(512->384)/sample 触发删除的 30 题为准：Full/sample 24/30；obcache(512->384)/sample 21/30；obcache(1024->768)/sample 24/30
- 以 obcache(1024->768)/sample 触发删除的 30 题为准：Full/sample 24/30；obcache(512->384)/sample 21/30；obcache(1024->768)/sample 24/30
