"""Final screening, explicit review decisions and comparison to the previous run."""
import json
import hashlib
import re
from pathlib import Path
from evaluation.answer_screening import screen_answer, summarize_screening

ROOT = Path(__file__).resolve().parents[1]
NAME = "probe_guided_qwen06b_prompt_v2"
RESULT = ROOT / "results" / NAME
REPORT = ROOT / "reports" / NAME


def main():
    records = [json.loads(x) for x in (RESULT / "records.jsonl").read_text().splitlines()]
    if len(records) != 104:
        raise RuntimeError(f"Incomplete run: {len(records)}/104")
    assert len({(r["task"],r["method"],r["retention"]) for r in records}) == 104
    tasks = json.loads((RESULT/"tasks.json").read_text())
    assert tasks == json.loads((ROOT/"results/probe_guided_qwen06b_pilot/tasks.json").read_text())
    for task in tasks:
        a,b,c = map(int,re.findall(r"\d+",task["question"]))
        assert a*b-c == task["answer"]
    for r in records:
        assert r["expected"] == tasks[r["task"]]["answer"]
    decisions_path = RESULT / "review_decisions.json"
    decisions = json.loads(decisions_path.read_text(encoding="utf-8")) if decisions_path.exists() else {}
    pending = []
    for i, r in enumerate(records):
        r["case_index"] = i
        screen = screen_answer(r["text"], r["truncated"])
        r["final_screening"] = screen
        r["predicted"] = screen["answer"]
        r["correct"] = (r["predicted"] == r["expected"]) if screen["status"] == "parsed" else None
        if screen["status"] == "needs_review":
            if str(i) in decisions:
                decision = decisions[str(i)]
                assert decision["text_sha256"] == hashlib.sha256(r["text"].encode()).hexdigest()
                assert decision["note"]
                assert decision["status"] in {"numeric_answer", "no_definite_answer", "conflicting_answers"}
                r["review_decision"] = decision
                r["predicted"] = decision.get("answer")
                r["correct"] = r["predicted"] is not None and r["predicted"] == r["expected"]
            else:
                pending.append(dict(case_index=i, task=r["task"], method=r["method"],
                    retention=r["retention"], expected=r["expected"], screening=screen,text=r["text"]))
    flagged = [r for r in records if r["final_screening"]["status"] == "needs_review"]
    screening = dict(total=104,auto_flagged=len(flagged),reviewed=len(flagged)-len(pending),
        pending=pending,publication_status="needs_review" if pending else "ready")
    (RESULT / "final_screening.json").write_text(json.dumps(screening,ensure_ascii=False,indent=2),encoding="utf-8")
    (RESULT / "final_records.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in records)+"\n",encoding="utf-8")
    summary = summarize_screening(records)
    (RESULT / "final_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    if pending:
        print(json.dumps(screening,ensure_ascii=False,indent=2))
        return
    REPORT.mkdir(parents=True,exist_ok=True)
    old = json.loads((ROOT / "results/probe_guided_qwen06b_pilot/summary.json").read_text())
    table = [["方法", "保留率", "旧正确率", "新正确率", "新待复核", "严格末行"]]
    lines = ["# 提示词与判分筛查更新后的复验", "", "## 变更", "",
        "提示词在题目前后明确要求最终单独一行 FINAL: <integer>，不带单位、Markdown 或其他尾随内容。所有方案使用相同新提示。",
        "", "新增 evaluation/answer_screening.py，统一识别 FINAL、Final Answer、boxed、明确答案句及仅整数输出；对未识别、多个答案冲突、格式未完整解析、达到生成长度上限的输出标记待复核，correct=null，不静默计为答错。",
        "", "模型输出结束后逐条筛查；finalize_prompt_v2.py 还会在整轮结束后统一重新筛查，再读取显式复核记录。存在未解决项时不发布确定正确率，而给出上下界。",
        "", "15 项解析回归检查通过。旧 104 条输出重新检查可识别全部 8 条正确答案，并将 4 条无受支持明确答案标记待复核。复核规则预先确定为：末尾有明确完成的最终答案时采用该答案，前面的候选不自动覆盖它；若末尾未完成或内容自相矛盾无法确定最终值，则记录生成未给出确定答案。复核不通过参考答案反推模型想答什么。", "",
        "## 本轮设置", "", "与之前相同的本地 Qwen3-0.6B、8 道合成算术题、13 种配置，共 104 次生成，保留率 25%/50%/75%，贪心解码、96 token 上限。未覆盖旧结果。补偿算法及参数保持不变。",
        "", "新提示词比旧提示词长，缓存长度、选中的 KV 和探针位置都会改变，因此新旧差异是提示词整体变化的结果，不能解释为补偿算法改进。",
        "", "## 复核与结果", "", f"自动标记 {len(flagged)} 条，已逐条复核 {len(flagged)} 条，未解决 0 条。完整原文、筛查原因和复核判断分别保存在 final_records.jsonl、final_screening.json、review_decisions.json。", ""]
    for row in summary:
        prev = next(x for x in old if (x["method"],x["retention"])==(row["method"],row["retention"]))
        rr = [r for r in records if (r["method"],r["retention"])==(row["method"],row["retention"])]
        strict = sum(r["final_screening"]["strict_final_line"] for r in rr)
        table.append([row["method"],str(row["retention"]),f'{prev["accuracy"]:.3f}',f'{row["accuracy"]:.3f}',"0",f"{strict}/8"])
    lines += ["|"+"|".join(table[0])+"|", "|"+"|".join(["---"]*6)+"|"]
    lines += ["|"+"|".join(r)+"|" for r in table[1:]]
    full = [r for r in records if r["method"] == "full"]
    compressed = [r for r in records if r["method"] != "full"]
    conclusion = f"完整缓存 {sum(r['correct'] for r in full)}/8；全部压缩配置合计 {sum(r['correct'] for r in compressed)}/96。"
    lines += ["", "## 重新分析", "", conclusion,
        "", f"{len(flagged)} 条自动标记是保守的复核提醒，不代表同样数量的答错或漏判。比如题目 0 的完整缓存先写 FINAL: 3，末尾算出 29 并写 FINAL: 29；筛查发现冲突后暂停自动判分，复核根据明确的末尾答案记为正确。",
        "", "新提示没有改善本次压缩正确率。完整缓存从 8/8 变为 7/8：题目 6 明确写出 150−13=25、FINAL: 25，正确答案应为 137，这是实际计算错误，不是格式提取错误。因提示词和输入长度同时变化，不应把这一差异解释成补偿算法退化或提升。",
        "", "格式合规与答案正确是两件事。本轮同时报告严格末行合规率和按内容判定的正确率。未严格遵守 FINAL 格式但有明确、无冲突答案的输出仍可正常判分；模糊或截断项先进入复核队列。",
        "", "本轮只能用于分析提示与判分可靠性，以及相同新提示下各压缩方法的表现。样本只有 8 题，不是 MATH-500，尚不能建立方法的泛化收益。若压缩仍答错，应继续检查输入 token 的保留情况、位置与缓存生成实现；仅根据输出不能确定根因。",
        "", "## 文件", "", "新增/修改代码：evaluation/answer_screening.py、scripts/check_answer_screening.py、scripts/run_probe_pilot.py、scripts/finalize_prompt_v2.py、scripts/record_prompt_v2_reviews.py、scripts/render_prompt_v2_report.py。原始 run_probe_pilot.sh 固定传 --prompt-version v1，保留旧提示词复现入口；新提示使用 --prompt-version v2。",
        "", "results/probe_guided_qwen06b_prompt_v2/ 中保留 config.json、tasks.json、records.jsonl、run.log；最终判分以 final_records.jsonl 与 final_summary.json 为准。review_decisions.json 记录逐条复核，不改写原始输出，也未为格式失败项重新生成答案。"]
    (REPORT / "REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(dict(screening=screening,summary=summary,conclusion=conclusion),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
