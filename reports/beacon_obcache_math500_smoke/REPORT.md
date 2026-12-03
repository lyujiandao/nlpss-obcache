## 本轮结论与定位

已接入 Beacon 风格的历史探针构建、OBCache-K 驱逐、value 补偿及独立验证回退。预实验使用 MATH-500 固定前 3 题，共 15 次生成，不是完整 500 题基准，也不是完整 BeaconKV 复现。

15 条输出仍需复核；截断或没有明确最终答案的输出未自动计错。表中“答案正确率”在存在待复核项时显示“待定”，不发布未经确认的分数。summary.json 中 accuracy 为 null，并给出上下界。

## 数据与固定配置

数据来自 HuggingFaceH4/MATH-500，完整 500 行保存在 data/math500/test.jsonl。版本 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be；文件 SHA256 见 source.json。选用原文件前 3 行，不按参考答案或模型表现筛选。只将 problem 输入模型，answer 和 solution 均不参与推理、探针构建或补偿选择。

模型为本地 Qwen3-0.6B，FP16、eager attention、greedy decoding、thinking 开启，最大生成 384 tokens。完整题目 KV 保留；生成 KV 达到 128 时压到 96，其中强制保留最近 16 条 KV。探针为 16 beacon＋16 recent；近期补偿基线使用 32 recent。ridge=0.01，每 KV head 最多调整 8 个保留的生成 value；不改输入题目的 key/value，也不改任何保留 key。

## 生成与评分状态

|方法|正确率|待复核|截断数|层驱逐次数|总耗时 s|
|---|---|---|---|---|---|
|完整缓存|待定|3|3|0|106.5|
|OBCache|待定|3|3|672|152.2|
|近期补偿|待定|3|3|672|178.4|
|Beacon 直接补偿|待定|3|3|672|180.3|
|Beacon 验证补偿|待定|3|3|672|190.8|

## 注意力输出误差

|方法|验证前|验证后|接受比例|后续误差前|后续误差后|
|---|---|---|---|---|---|
|近期补偿|0.02015|0.01871|0.91034|0.00151|0.00118|
|Beacon 直接补偿|0.00877|0.00889|1.00000|0.00181|0.00163|
|Beacon 验证补偿|0.00885|0.00856|0.79557|0.00185|0.00158|

## 本轮误差结果解读

Beacon 验证补偿的真实下一查询平均 MSE 从 0.001846 变为 0.001581；但 672 条层级记录中仍有 97 条误差升高，说明验证门控不能保证下一查询改善。这些记录只来自 3 道问题，层与事件之间高度相关，不能当作同等数量的独立测试样本。

近期补偿在本次表中也有较低误差，当前结果不能证明 Beacon 探针优于近期探针。各自的后续 query 和当前缓存受到此前生成与补偿影响；本轮不能作跨方法因果归因，更不能声称最终数学答案改善。

## 误差的含义与独立性

验证前后 MSE 是拟合之外的探针上的误差，目标为该次驱逐前当前缓存的注意力输出；该缓存可能已经经历更早的压缩，并不是从未压缩的完整缓存。开启验证时按 KV head 接受或回退，因此验证误差不增加由规则保证，不是独立收益证明。

后续误差使用驱逐后真实下一步产生的 query，不参与该次拟合或验证。固定该 query，对比驱逐前缓存、同样驱逐但不补偿的缓存、补偿缓存三者对被压缩历史的响应。诊断不包含新生成 token 的 KV，不是完整下一步 attention 输出，也不是完整未压缩模型轨迹；它只检验一次压缩对过去缓存的近似。不同方法的后续轨迹可能不同，不能把这些平均值当成严格配对的跨方法比较。

## Probe 构建与参考方法

参考 BeaconKV 官方 compression.py：按 batch/head 分别在 pre-RoPE query 上做余弦 FPS；起点取平均相似度最低的 query；持续查询池填满后由 32 条压为 16 条，再接收新 query。beacon 沿用最近一次持续 FPS 的代表前缀，不在每次驱逐时额外重选；单独保留最近 16 条 query。beacon 在使用时对齐当前绝对 RoPE 位置，recent 使用各自原始位置。

本项目独立实现上述机制，没有调用 BeaconKV 的 max-attention 驱逐规则。OBCache-K 使用固定的最近 16 条 query 打分，然后对生成历史执行 topk，并强制保留完整题目与最近窗口。不同补偿方案首次驱逐的选择哈希已核对一致；后续因生成轨迹不同，不强求选择一致。

## 验证隔离、位置与开销

拟合/验证按照原始 query token 的绝对位置奇偶划分。即使同一原始 query 同时被历史池和近期窗口选中，也只能进入同一组，避免重复样本跨组。causal mask 使用驱逐后仍保留的真实绝对 key 位置，不把物理缓存下标当作位置。

记录每次层级驱逐、接受率、FPS 更新次数、查询池字节数、下一查询误差、总生成时间和 CUDA allocated 峰值。总时间包含 prefill、维护探针、补偿、诊断与生成；包含影子缓存诊断的额外显存，不能作为部署版最小开销。查询池采用单独近期 ring buffer，存储布局与官方共享缓冲实现不同。当前 OBCache 和近期基线也复用该控制器，含有冗余的历史池维护；这些耗时不能用于估计 Beacon 相对基线的纯新增开销。

## 检查与局限

10 项集成检查通过：逐 head FPS 对照、在线池有界、beacon 对齐、源 token 拟合验证隔离、首次 OBCache 选择一致、输入 key/value 不变、多次驱逐后的有限输出、绝对位置正确、验证回退误差约束、后续查询诊断与释放。另有 10 项数学评分检查通过，覆盖分数等价、符号表达式、嵌套 boxed、错误答案与截断/冲突输出。

本轮是工程 smoke test，3 题和较短生成上限不能判断数学性能。不能因为局部 MSE 降低就声称信息更完整，不能把待复核算成 0 分，也不能把本实现称为完整 BeaconKV。正式性能评估还需要更长生成、更多题、多个预算与模型、严格复核数学答案。

## 复现与来源

WSL 使用 /home/ZijiLyu/miniconda3/envs/obcache/bin/python，项目根目录设 PYTHONPATH=.。先运行 scripts/prepare_math500.py 下载数据；数学评分依赖安装在 .runtime/math_grader，固定版本见 kvpress/requirements-math500.txt。运行 scripts/check_beacon_obcache.py、scripts/check_math500_grading.py，然后运行 scripts/run_beacon_math500.py --model 本地快照路径 --tasks 3 --max-new-tokens 384。扩大样本或长度时必须使用新的 --output 目录。

参考：https://github.com/aiha-lab/BeaconKV/blob/main/beaconkv/compression.py ；https://arxiv.org/abs/2609.04971 ；https://huggingface.co/datasets/HuggingFaceH4/MATH-500 ；https://github.com/huggingface/Math-Verify 。superseded_attempt 是修正查询时序前被中断的未完成尝试，完全排除在结果之外。
