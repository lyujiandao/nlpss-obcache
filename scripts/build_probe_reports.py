"""Re-score saved outputs consistently and build Chinese PDF/Markdown reports."""
import hashlib
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
NAME = "probe_guided_qwen06b_pilot"
RESULT = ROOT / "results" / NAME
REPORT = ROOT / "reports" / NAME


def paragraph(text, style):
    return Paragraph(escape(text).replace("\n", "<br/>"), style)


def make_pdf(path, title, sections):
    pdfmetrics.registerFont(TTFont("STSong-Light", "C:/Windows/Fonts/simsun.ttc", subfontIndex=0))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CN", fontName="STSong-Light", fontSize=9.5,
        leading=14, wordWrap="CJK", spaceAfter=6))
    styles.add(ParagraphStyle(name="CNT", fontName="STSong-Light", fontSize=19,
        leading=26, alignment=TA_CENTER, spaceAfter=18))
    styles.add(ParagraphStyle(name="CNH", fontName="STSong-Light", fontSize=13,
        leading=20, spaceBefore=12, spaceAfter=8, keepWithNext=True))
    story = [paragraph(title, styles["CNT"])]
    for heading, body in sections:
        story.append(paragraph(heading, styles["CNH"]))
        if isinstance(body, list):
            data = [[paragraph(str(c), styles["CN"]) for c in row] for row in body]
            widths = [105, 48, 55, 75, 76, 104] if len(body[0]) == 6 else None
            table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E7EEF5")),
                ("VALIGN",(0,0),(-1,-1),"TOP"), ("LINEBELOW",(0,0),(-1,0),0.5,colors.grey),
                ("BOTTOMPADDING",(0,0),(-1,-1),4)]))
            story.append(table)
        else:
            for p in body.split("\n\n"):
                story.append(paragraph(p, styles["CN"]))
    def footer(canvas, doc):
        canvas.setFont("STSong-Light", 9)
        canvas.drawString(40, 26, "OBCache | Qwen3-0.6B 探针补偿预实验")
        canvas.drawRightString(555, 26, str(doc.page))
    SimpleDocTemplate(str(path), pagesize=(595,842), rightMargin=40,leftMargin=40,
        topMargin=40,bottomMargin=44).build(story, onFirstPage=footer,onLaterPages=footer)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    records = [json.loads(x) for x in (RESULT/"records.jsonl").read_text().splitlines()]
    config = json.loads((RESULT/"config.json").read_text())
    expected = config["tasks"]*13
    if len(records) != expected:
        raise RuntimeError(f"Incomplete experiment: {len(records)}/{expected}")
    if len(set((r["task"],r["method"],r["retention"]) for r in records)) != expected:
        raise RuntimeError("Duplicate or missing case")
    for r in records:
        matches = re.findall(r"(?:FINAL\s*:|Final Answer\s*:?)\s*\**\s*(-?\d+)", r["text"], re.I)
        r["predicted"] = int(matches[-1]) if matches else None
        r["correct"] = r["predicted"] == r["expected"]
    (RESULT/"rescored_records.jsonl").write_text("\n".join(json.dumps(r) for r in records)+"\n", encoding="utf-8")
    summary = []
    for name, retention in sorted(set((r["method"],r["retention"]) for r in records)):
        rows = [r for r in records if (r["method"],r["retention"])==(name,retention)]
        ds = [d for r in rows for d in r["diagnostics"] if not d.get("skipped")]
        avg = lambda key: sum(r[key] for r in rows)/len(rows)
        summary.append(dict(method=name,retention=retention,n=len(rows),
            accuracy=avg("correct"),parsed=sum(r["predicted"] is not None for r in rows),
            compression_ms=avg("compression_ms"),extra_peak_mib=avg("compression_extra_peak_bytes")/2**20,
            validation_before=sum(d["before"] for d in ds)/len(ds) if ds else None,
            validation_final=sum(d["final"] for d in ds)/len(ds) if ds else None,
            acceptance=sum(d["accepted"] for d in ds)/len(ds) if ds else None))
    (RESULT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    names = dict(full="完整缓存",obcache="原始 OBCache",recent="仅近期＋验证",
                 history_always="历史＋近期/直接",history_validated="历史＋近期/验证")
    table = [["方法", "保留率", "正确率", "压缩 ms", "额外 MiB", "验证误差(后/前)"]]
    for r in summary:
        error = "-" if r["validation_before"] is None else f'{r["validation_final"]:.5f}/{r["validation_before"]:.5f}'
        table.append([names[r["method"]],f'{r["retention"]:.2f}',f'{r["accuracy"]:.3f}',
            f'{r["compression_ms"]:.1f}',f'{r["extra_peak_mib"]:.2f}',error])
    sims = json.loads((RESULT/"simulated_ablations.json").read_text())
    sim_lines = []
    for mode in ["recent","historical_recent"]:
        for validation in [False,True]:
            rows = [r for r in sims if r["mode"]==mode and r["validation"]==validation]
            harmful = sum(r["future_mse"]>r["eviction_future_mse"] for r in rows)
            sim_lines.append(f'{mode}，验证={validation}：{harmful}/{len(rows)} 组独立未来查询误差高于仅驱逐；平均 MSE={sum(r["future_mse"] for r in rows)/len(rows):.6f}。')
    sections = [
        ("实验定位与范围", "本次按用户后续要求，先使用本地轻量 Qwen3-0.6B 做模拟和流程预实验。不是 proposal 的 Qwen3-4B/MATH-500 正式评测，不能据此声称数学推理基准性能提高。未下载模型或数据。\n\n实现沿用原项目的 prefill 后压缩；尚未实现长推理生成中的周期性再压缩和持久历史查询池。此限制需要在正式实验前补齐。"),
        ("设置与公平性", f"共 {config['tasks']} 道固定生成的两步整数算术题，每题 13 种配置，共 {len(records)} 次生成；随机种子 42。每题所有方案复用同一完整 prefill 缓存与相同第一个生成 token。各压缩配置在同一保留率下使用同一 OBCache-K 排序及预算，只改变 value 补偿。保留率 0.25/0.50/0.75。32 个探针按时间排序后交替分成拟合与验证，各 16 个；近期方案也使用相同总预算。历史方案用归一化查询的余弦最远点选择 16 个较早查询，加 16 个近期查询。L2 系数 0.01，每 KV head 最多修改 8 个 value。\n\nCUDA FP16，单卡 RTX 5060 Laptop 8 GB；PyTorch 2.11.0+cu128 / Transformers 5.3.0。贪心解码，关闭 thinking，最多 96 tokens。没有训练或使用目标答案选择补偿超参数。"),
        ("实际模型结果",table),
        ("指标解释", "正确率采用最终答案标记后的整数精确匹配；FINAL 与 Final Answer 格式均接受，未解析时算错。原始输出和统一重评分均保存，避免修改原始日志。本轮运行中发现模型输出 Final Answer 格式，早期解析器只识别 FINAL；因此原始 records.jsonl 及 run.log 的 predicted/correct 不是最终评分。最终结论一律使用 rescored_records.jsonl 和 summary.json；所有方案按同一修正规则重新评分。\n\n验证误差是各层、KV head 的注意力输出均方误差均值，查询来自该次 prefill 且不参与拟合。验证接受规则本身保证该组探针误差不升高，因此不能视为独立泛化证据。不同探针方案的验证查询不同，误差绝对值不宜直接横向比较。\n\n压缩时间包含打分、探针重建/选择、求解与验证，并在计时边界同步 CUDA；不包含模型加载、原始 prefill、缓存复制或解码。额外显存是缓存复制完成后、压缩期间的 allocated 峰值增量，不是端到端显存峰值，也不包含原始 hidden_states 捕获成本。未充分预热，且样本很少，时间只能作工程参考。"),
        ("随机张量消融与独立未来查询", "另在 CPU 上构造固定种子 GQA 张量：128 个 token、2 个 KV heads、4 个 query heads、head_dim=16、保留偶数位置。探针模式 2 种，数量 16/32/48，L2 系数 0.001/0.01/0.1，修改 value 数量 4/8/16，验证开关 2 种，共 108 组。另采样 24 个独立未来查询，均可访问完整历史位置，且不参与选择、拟合或验证。这是机制模拟，不是实际模型未来查询。\n\n"+"\n\n".join(sim_lines)),
        ("可靠性与结论边界", "数值检查通过 9 项，包括输入不变、key 不变、固定大小、GQA 共用 value、验证接受后的误差不增加、拟合验证互斥和空拟合集回退。历史查询使用原始位置做 causal mask，若驱逐后某查询没有可见保留 key，该查询从拟合/验证中排除，避免 NaN。验证以实际 FP16 写回值计算，而非理想 FP32 解。\n\n该小样本只用于发现实现问题，无法建立性能显著性；独立未来查询可能在验证通过后仍变差。随机张量消融不能替代真实 Qwen 消融，验证 MSE 改善不能替代推理正确率。下阶段需运行正式 MATH-500、Qwen3-4B、多种子和更长生成，加入实际后续查询误差测量、周期性驱逐、持久查询池及完整显存/时间统计。"),
        ("复现与结果索引", "运行 scripts/run_probe_pilot.py，传 --model 本地快照绝对路径；运行 scripts/check_probe_compensation.py 完成数值和模拟消融。均在项目根目录设置 PYTHONPATH=.，使用 WSL obcache 环境。\n\nresults/"+NAME+"/ 中：config.json 保存配置；tasks.json 保存问题与答案；records.jsonl 为原始逐例记录和 head 级诊断；rescored_records.jsonl 为统一格式重评分；summary.json 为最终汇总；numerical_checks.json 与 simulated_ablations.json 为数值检查和 108 组消融。原始运行日志另存于该目录。")]
    full = next(r for r in summary if r["method"] == "full")
    findings = [f"完整缓存正确 {round(full['accuracy']*full['n'])}/{full['n']}。"]
    for retention in config["retention"]:
        base = next(r for r in summary if r["method"]=="obcache" and r["retention"]==retention)
        hist = next(r for r in summary if r["method"]=="history_validated" and r["retention"]==retention)
        findings.append(f"保留率 {retention:.2f}：OBCache 正确率 {base['accuracy']:.3f}；历史＋近期＋验证 {hist['accuracy']:.3f}；验证接受比例 {hist['acceptance']:.3f}。")
    findings.append("本实验的短提示与强压缩设置会直接删除题干关键数字，不能代表长推理压缩分布。应先保持这些失败例作为回归样例，再在较长上下文和真实数学题中检验泛化；不应根据本小样本挑选最优超参数。")
    sections.insert(3,("结果解读", "\n\n".join(findings)))
    make_pdf(REPORT/"实验报告.pdf", "探针引导 KV 补偿：轻量预实验", sections)
    markdown = []
    for h, body in sections:
        markdown += ["## "+h, ""]
        if isinstance(body,list):
            markdown += ["|"+"|".join(body[0])+"|", "|"+"|".join(["---"]*len(body[0]))+"|"]
            markdown += ["|"+"|".join(row)+"|" for row in body[1:]]
        else:
            markdown.append(body)
        markdown.append("")
    (REPORT/"REPORT.md").write_text("\n".join(markdown),encoding="utf-8")
    changes = [
        ("实现范围", "本次完成 prefill 阶段的历史/近期探针、固定 key 的 value 补偿、独立验证与回退，以及轻量模型对照实验。沿用 OBCache 的固定预算选择；不改变原始 OBCache 类。用户后续允许先用轻量模型模拟，故正式 Qwen3-4B 和 MATH-500 留到下一阶段。"),
        ("新增类与文件", "kvpress/presses/probe_guided_press.py 新增 ProbeGuidedOBCachePress，继承 OBCacheSnapKVPress。其 compress() 先调用原始 score() 并 topk 标记保留项，再重建带 QK normalization 和 RoPE 的查询，选择探针，执行补偿后返回相同大小的压缩缓存。diagnostics 保存逐层逐 head 的验证前后误差、接受状态和有效查询数。\n\n同文件 select_probes() 提供近期和历史＋近期选择。compensate() 独立实现 attention matching、causal mask、GQA 共享修正、正则化求解和验证回退。\n\nkvpress/__init__.py 增加 ProbeGuidedOBCachePress 导入和 __all__ 导出。scripts/run_probe_pilot.py 负责离线轻量模型、固定合成题、13 种配置、显存/时间与逐例输出。scripts/check_probe_compensation.py 负责 9 项检查与 108 组模拟消融。scripts/build_probe_reports.py 负责统一重评分与生成中文 PDF、Markdown 报告。"),
        ("算法与 proposal 对应", "1. KV 选择：沿用 OBCache-K 打分与 topk，拟合前仍保留原始 KV。\n\n2. 探针：从推理 prefill 的层输入重建实际 query，历史部分用余弦多样性选择，结合近期 query；按查询位置交替划分拟合与验证。\n\n3. 补偿：分别计算原始 attention 输出与模拟驱逐输出，R 为二者差。按拟合 attention 权重平方和选择少量保留 value，解 (A^T A + lambda I) DeltaV = A^T R，keys 固定；同一 KV head 下的多个 query heads 作为同一拟合系统的多行，避免 GQA 错误地生成多份 value。\n\n4. 验证：在不参与拟合的 query 上比较实际写回 dtype 的候选缓存误差。仅严格改善且有限时接受；否则回到未补偿的驱逐缓存。无有效拟合或验证行也回退。接受/拒绝按 KV head 决定。"),
        ("接口与使用", "from kvpress import ProbeGuidedOBCachePress\npress = ProbeGuidedOBCachePress(compression_ratio=0.5, window_size=8, pruning_score='obcache-k', probe_budget=32, ridge=0.01, update_states=8, validate_compensation=True)\n\ncompression_ratio 为移除比例；报告 retention 为保留比例，二者互补。probe_mode='recent' 用于近期基线；validate_compensation=False 用于始终补偿消融。默认验证开启。缓存不压缩时直接返回，不做补偿。"),
        ("运行与复核", "运行环境：WSL Ubuntu /home/ZijiLyu/miniconda3/envs/obcache/bin/python。模型：本地 Qwen3-0.6B 快照 c1899de289a04d12100db370d81485cdf75e47ca。所有新增代码、结果与报告在 OBCache 项目内。实验不访问网络。\n\n预实验入口直接在完整 prefill 后按层调用 compress()，随后通过显式 position_ids 保持原始绝对位置继续生成；不依赖旧 BasePress forward_hook 的 cache_position 假设。新增类覆盖 forward_hook，适配 Transformers 5.x 未传 cache_position 的情况，并仅处理 fresh prefill；已用随机初始化的两层微型 Qwen3 验证公开 context manager 的压缩及单步生成。实际预训练模型的主实验仍使用直接 compress 路径。详细结果见 reports/"+NAME+"/实验报告.pdf。"),
        ("仍需完成的正式工作", "当前查询池只覆盖一次 prefill，不跨生成步骤累积。没有长推理中多轮压缩，没有 MATH-500，没有 Qwen3-4B 评测。真实模型消融已覆盖探针来源与验证开关；正则系数、探针数量和更新状态数的网格消融仅在随机张量上完成。后续按 proposal 升级时需要真实模型重复这些消融并评估独立未来 query。")]
    make_pdf(ROOT/"reports"/"中文说明.pdf", "OBCache 探针补偿：中文修改说明", changes)
    (ROOT/"reports"/"中文说明.md").write_text("\n\n".join("## "+h+"\n\n"+b for h,b in changes),encoding="utf-8")
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [ROOT/"kvpress/presses/probe_guided_press.py",ROOT/"scripts/run_probe_pilot.py",
                          RESULT/"records.jsonl",RESULT/"rescored_records.jsonl",RESULT/"summary.json"]}
    (RESULT/"sha256.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
