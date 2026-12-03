"""Summarize the smoke test without counting pending/truncated answers as wrong."""
import json
import shutil
from pathlib import Path
from scripts.build_probe_reports import make_pdf

ROOT=Path(__file__).resolve().parents[1]
NAME="beacon_obcache_math500_smoke"
RESULT=ROOT/"results"/NAME
REPORT=ROOT/"reports"/NAME


def markdown(sections):
    lines=[]
    for heading,body in sections:
        lines += ["## "+heading,""]
        if isinstance(body,list):
            lines += ["|"+"|".join(body[0])+"|", "|"+"|".join(["---"]*len(body[0]))+"|"]
            lines += ["|"+"|".join(map(str,row))+"|" for row in body[1:]]
        else:
            lines.append(body)
        lines.append("")
    return "\n".join(lines)


def main():
    config=json.loads((RESULT/"config.json").read_text())
    records=[json.loads(x) for x in (RESULT/"records.jsonl").read_text().splitlines()]
    expected=config["tasks"]*len(config["methods"])
    if len(records)!=expected: raise ValueError(f"Run incomplete: {len(records)}/{expected}")
    assert len({(r["task"],r["method"]) for r in records})==expected
    tasks=json.loads((RESULT/"tasks.json").read_text())
    assert all(r["gold"]==tasks[r["task"]]["answer"] and r["unique_id"]==tasks[r["task"]]["unique_id"] for r in records)
    # On each fixed problem, first eviction must use the same OBCache selection.
    for task in range(config["tasks"]):
        first=[]
        for r in records:
            if r["task"]==task and r["events"]:
                first.append(r["events"][0]["index_sha256"])
        assert len(set(first))<=1, "Unexpected first-eviction selection mismatch"
    methods=dict(full="完整缓存",obcache="OBCache",recent="近期补偿",beacon_always="Beacon 直接补偿",beacon_validated="Beacon 验证补偿")
    summary=[]
    table=[["方法","正确率","待复核","截断数","层驱逐次数","总耗时 s"]]
    error_table=[["方法","验证前","验证后","接受比例","后续误差前","后续误差后"]]
    for method in config["methods"]:
        rr=[r for r in records if r["method"]==method]
        ds=[d for r in rr for e in r["events"] for d in e["diagnostics"] if not d.get("skipped")]
        future=[d for r in rr for d in r["future_errors"]]
        n=len(rr)
        correct=sum(r["grading"]["correct"] is True for r in rr)
        pending=sum(r["grading"]["status"]!="graded" for r in rr)
        avg=lambda seq,key: sum(x[key] for x in seq)/len(seq) if seq else None
        row=dict(method=method,n=n,confirmed_correct=correct,pending=pending,
            accuracy=None if pending else correct/n,accuracy_lower_bound=correct/n,
            accuracy_upper_bound=(correct+pending)/n,
            truncated=sum(r["truncated"] for r in rr),layer_events=sum(len(r["events"]) for r in rr),
            total_seconds=sum(r["seconds"] for r in rr),peak_allocated_mib=max(r["peak_allocated_mib"] for r in rr),
            validation_before=avg(ds,"before"),validation_after=avg(ds,"final"),acceptance=avg(ds,"accepted"),
            independent_future_before=avg(future,"before"),independent_future_after=avg(future,"after"),
            independent_future_queries=len(future),
            future_worse=sum(d["after"]>d["before"] for d in future),
            max_per_layer_query_pool_bytes=max((e["query_pool_bytes"] for r in rr for e in r["events"]),default=0))
        summary.append(row)
        table.append([methods[method],"待定" if pending else f"{correct}/{n}",str(pending),str(row["truncated"]),str(row["layer_events"]),f"{row['total_seconds']:.1f}"])
        if ds:
            fmt=lambda x: "-" if x is None else f"{x:.5f}"
            error_table.append([methods[method],fmt(row["validation_before"]),fmt(row["validation_after"]),
                fmt(row["acceptance"]),fmt(row["independent_future_before"]),fmt(row["independent_future_after"])])
    (RESULT/"summary.json").write_text(json.dumps(summary,indent=2))
    REPORT.mkdir(parents=True,exist_ok=True)
    pending_total=sum(r["grading"]["status"]!="graded" for r in records)
    sections=[
        ("本轮结论与定位",f"已接入 Beacon 风格的历史探针构建、OBCache-K 驱逐、value 补偿及独立验证回退。预实验使用 MATH-500 固定前 {config['tasks']} 题，共 {expected} 次生成，不是完整 500 题基准，也不是完整 BeaconKV 复现。\n\n{pending_total} 条输出仍需复核；截断或没有明确最终答案的输出未自动计错。表中“答案正确率”在存在待复核项时显示“待定”，不发布未经确认的分数。summary.json 中 accuracy 为 null，并给出上下界。"),
        ("数据与固定配置",f"数据来自 HuggingFaceH4/MATH-500，完整 500 行保存在 data/math500/test.jsonl。版本 {config['source']['revision']}；文件 SHA256 见 source.json。选用原文件前 {config['tasks']} 行，不按参考答案或模型表现筛选。只将 problem 输入模型，answer 和 solution 均不参与推理、探针构建或补偿选择。\n\n模型为本地 Qwen3-0.6B，FP16、eager attention、greedy decoding、thinking 开启，最大生成 {config['max_new_tokens']} tokens。完整题目 KV 保留；生成 KV 达到 {config['decode_max']} 时压到 {config['decode_min']}，其中强制保留最近 16 条 KV。探针为 16 beacon＋16 recent；近期补偿基线使用 32 recent。ridge=0.01，每 KV head 最多调整 8 个保留的生成 value；不改输入题目的 key/value，也不改任何保留 key。"),
        ("生成与评分状态",table),
        ("注意力输出误差",error_table),
        ("误差的含义与独立性", "验证前后 MSE 是拟合之外的探针上的误差，目标为该次驱逐前当前缓存的注意力输出；该缓存可能已经经历更早的压缩，并不是从未压缩的完整缓存。开启验证时按 KV head 接受或回退，因此验证误差不增加由规则保证，不是独立收益证明。\n\n后续误差使用驱逐后真实下一步产生的 query，不参与该次拟合或验证。固定该 query，对比驱逐前缓存、同样驱逐但不补偿的缓存、补偿缓存三者对被压缩历史的响应。诊断不包含新生成 token 的 KV，不是完整下一步 attention 输出，也不是完整未压缩模型轨迹；它只检验一次压缩对过去缓存的近似。不同方法的后续轨迹可能不同，不能把这些平均值当成严格配对的跨方法比较。"),
        ("Probe 构建与参考方法", "参考 BeaconKV 官方 compression.py：按 batch/head 分别在 pre-RoPE query 上做余弦 FPS；起点取平均相似度最低的 query；持续查询池填满后由 32 条压为 16 条，再接收新 query。beacon 沿用最近一次持续 FPS 的代表前缀，不在每次驱逐时额外重选；单独保留最近 16 条 query。beacon 在使用时对齐当前绝对 RoPE 位置，recent 使用各自原始位置。\n\n本项目独立实现上述机制，没有调用 BeaconKV 的 max-attention 驱逐规则。OBCache-K 使用固定的最近 16 条 query 打分，然后对生成历史执行 topk，并强制保留完整题目与最近窗口。不同补偿方案首次驱逐的选择哈希已核对一致；后续因生成轨迹不同，不强求选择一致。"),
        ("验证隔离、位置与开销", "拟合/验证按照原始 query token 的绝对位置奇偶划分。即使同一原始 query 同时被历史池和近期窗口选中，也只能进入同一组，避免重复样本跨组。causal mask 使用驱逐后仍保留的真实绝对 key 位置，不把物理缓存下标当作位置。\n\n记录每次层级驱逐、接受率、FPS 更新次数、查询池字节数、下一查询误差、总生成时间和 CUDA allocated 峰值。总时间包含 prefill、维护探针、补偿、诊断与生成；包含影子缓存诊断的额外显存，不能作为部署版最小开销。查询池采用单独近期 ring buffer，存储布局与官方共享缓冲实现不同。当前 OBCache 和近期基线也复用该控制器，含有冗余的历史池维护；这些耗时不能用于估计 Beacon 相对基线的纯新增开销。"),
        ("检查与局限", "10 项集成检查通过：逐 head FPS 对照、在线池有界、beacon 对齐、源 token 拟合验证隔离、首次 OBCache 选择一致、输入 key/value 不变、多次驱逐后的有限输出、绝对位置正确、验证回退误差约束、后续查询诊断与释放。另有 10 项数学评分检查通过，覆盖分数等价、符号表达式、嵌套 boxed、错误答案与截断/冲突输出。\n\n本轮是工程 smoke test，3 题和较短生成上限不能判断数学性能。不能因为局部 MSE 降低就声称信息更完整，不能把待复核算成 0 分，也不能把本实现称为完整 BeaconKV。正式性能评估还需要更长生成、更多题、多个预算与模型、严格复核数学答案。"),
        ("复现与来源", "WSL 使用 /home/ZijiLyu/miniconda3/envs/obcache/bin/python，项目根目录设 PYTHONPATH=.。先运行 scripts/prepare_math500.py 下载数据；数学评分依赖安装在 .runtime/math_grader，固定版本见 kvpress/requirements-math500.txt。运行 scripts/check_beacon_obcache.py、scripts/check_math500_grading.py，然后运行 scripts/run_beacon_math500.py --model 本地快照路径 --tasks 3 --max-new-tokens 384。扩大样本或长度时必须使用新的 --output 目录。\n\n参考：https://github.com/aiha-lab/BeaconKV/blob/main/beaconkv/compression.py ；https://arxiv.org/abs/2609.04971 ；https://huggingface.co/datasets/HuggingFaceH4/MATH-500 ；https://github.com/huggingface/Math-Verify 。superseded_attempt 是修正查询时序前被中断的未完成尝试，完全排除在结果之外。")]
    beacon=next(r for r in summary if r["method"]=="beacon_validated")
    sections.insert(4,("本轮误差结果解读",
        f"Beacon 验证补偿的真实下一查询平均 MSE 从 {beacon['independent_future_before']:.6f} 变为 {beacon['independent_future_after']:.6f}；但 {beacon['independent_future_queries']} 条层级记录中仍有 {beacon['future_worse']} 条误差升高，说明验证门控不能保证下一查询改善。这些记录只来自 3 道问题，层与事件之间高度相关，不能当作同等数量的独立测试样本。\n\n近期补偿在本次表中也有较低误差，当前结果不能证明 Beacon 探针优于近期探针。各自的后续 query 和当前缓存受到此前生成与补偿影响；本轮不能作跨方法因果归因，更不能声称最终数学答案改善。"))
    make_pdf(REPORT/"实验报告.pdf","Beacon 探针＋OBCache：MATH-500 预实验",sections)
    (REPORT/"REPORT.md").write_text(markdown(sections),encoding="utf-8")
    explanation=[
        ("当前分工与范围", "BeaconKV 的查询维护机制负责构建历史探针；OBCache-K 决定删除哪些生成 KV；保留 value 通过正则化最小二乘拟合，再由独立验证探针接受或回退。题目缓存完整保留，压缩发生在生成过程中，支持重复触发。当前支持 Qwen3 风格模型、单样本、单 token decode 和 DynamicCache。\n\n这是 Beacon 风格探针与 OBCache 的组合，不是完整 BeaconKV。旧的 prefill 探针实现保留用于复查历史实验，新实验使用 BeaconOBCachePress。"),
        ("新增核心类", "kvpress/presses/beacon_obcache_press.py：\n\nBeaconQueryBank：按每个 head 保存有界的 pre-RoPE 查询池及绝对来源位置；池填满后 Continual FPS 由 32 条压为 16 条；单独维护近期查询。observation() 将历史 beacon 对齐到当前 RoPE 位置，将近期 query 保持在原位置。\n\nBeaconOBCachePress：上下文管理器注册 attention hook，prefill 初始化，decode 收集 query。达到预算时调用原始 OBCache scoring mixin 选择保留 KV，再执行补偿。维护每层真实 key 位置、驱逐诊断、验证接受情况与独立下一查询误差；退出时移除 hook、释放影子缓存。每次生成必须新建实例。\n\nkvpress/__init__.py 导出 BeaconOBCachePress。原始 OBCache 类不改变；旧 ProbeGuidedOBCachePress 仍存在。"),
        ("新增算法函数", "per_head_fps()：按 batch/head 独立进行余弦最远点采样，避免平均不同 head 后丢失差异。rotate_queries()：使用模型自身 rotary embedding 和真实绝对位置计算 RoPE。attention_weights()：支持 GQA 与每个 KV head 不同的保留位置。fit_values()：跨同一个 KV head 的 query heads 联合拟合共享 value，解 L2 正则化最小二乘；只调整少量保留的生成 value，不动题目 value 和所有 key。\n\n源 query token 的奇偶决定拟合或验证角色，重复来源不会跨组。验证使用实际 FP16 候选写回值，有限且误差严格下降才接受；否则返回未补偿的驱逐结果。"),
        ("数据与数学评分", "scripts/prepare_math500.py 下载 MATH-500 官方文件并保存版本和 SHA256。evaluation/math500_grading.py 通过括号平衡提取嵌套 boxed，再使用 Math-Verify 比较数学等价性；分数、符号、坐标不能沿用旧整数解析器。未识别、冲突、未闭合 boxed 或截断时标记 needs_review、correct=null。scripts/check_math500_grading.py 覆盖关键漏判与误判回归场景。\n\n评分依赖隔离于项目 .runtime/math_grader，不修改现有 conda 的依赖。kvpress/requirements-math500.txt 固定版本；.gitignore 排除该本地依赖目录。"),
        ("运行、检查与结果", "scripts/run_beacon_math500.py 负责五种方案、固定题目、逐条生成与评分、驱逐诊断、后续查询误差、时间和显存。--tasks 控制题数，--max-new-tokens 控制生成上限，--decode-max/--decode-min 控制生成 KV 驱逐预算，--output 必须使用新目录以保护已有结果。\n\nscripts/check_beacon_obcache.py 用微型真实 Qwen3 模块检查多次驱逐、位置、输入不变、选择一致和回退。scripts/build_beacon_math500_reports.py 汇总结果并生成本说明与本轮实验报告。结果在 results/beacon_obcache_math500_smoke/，详细报告在 reports/beacon_obcache_math500_smoke/。"),
        ("接口示例与限制", "from kvpress import BeaconOBCachePress\npress = BeaconOBCachePress(method='beacon_validated', decode_max=128, decode_min=96)\nwith press(model):\n    # 完整 prefill 后逐 token 生成；每步同时设置 press.position 与 model 的 position_ids。\n\n本接口初期用于专用 runner，不等同于原 BasePress 的通用 pipeline 接口。首次接入只支持 batch=1，不支持复用已有缓存启动、beam search、量化 KV 或多 token decode chunk。持久历史池会在每个新问题时重新创建，绝不跨样本混用。完整输入保留会影响总显存预算解释，decode budget 不包含输入题目。\n\n数学评分的待复核项不能自动归为错误；本次小样本和短生成上限不支持性能收益结论。")]
    existing=ROOT/"reports/中文说明.pdf"
    backup=ROOT/"reports/中文说明_prefill旧版.pdf"
    if existing.exists() and not backup.exists(): shutil.copyfile(existing,backup)
    make_pdf(existing,"OBCache：Beacon 历史探针中文说明",explanation)
    (ROOT/"reports/中文说明.md").write_text(markdown(explanation),encoding="utf-8")
    print(json.dumps(dict(records=len(records),pending=pending_total,summary=summary),indent=2))


if __name__=="__main__":
    main()
