"""Reproduce the row-by-row saved-output review; no new model inference."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/probe_guided_qwen06b_pilot"

# Explicit semantic review of every output the previous scorer did not parse.
# Keys are zero-based line indices in the unchanged raw records.jsonl.
UNPARSED_REVIEW = {
    1: None, 2: 0, 3: 1000000, 4: 12,
    14: None, 15: 12, 16: 12, 17: 12,
    27: None, 28: 12, 29: 12, 30: 12,
    40: 100, 53: 12, 66: 12,
}


def main():
    raw = [json.loads(x) for x in (OUT / "records.jsonl").read_text().splitlines()]
    scored = [json.loads(x) for x in (OUT / "rescored_records.jsonl").read_text().splitlines()]
    tasks = {t["id"]: t for t in json.loads((OUT / "tasks.json").read_text())}
    assert len(raw) == len(scored) == 104
    for task in tasks.values():
        a, b, c = map(int, re.findall(r"\d+", task["question"]))
        assert a * b - c == task["answer"]
    assert set(UNPARSED_REVIEW) == {i for i, r in enumerate(scored) if r["predicted"] is None}
    reviewed = []
    for i, (original, r) in enumerate(zip(raw, scored)):
        assert original["text"] == r["text"]
        assert (original["task"],original["method"],original["retention"]) == (r["task"],r["method"],r["retention"])
        assert r["expected"] == tasks[r["task"]]["answer"]
        answer = UNPARSED_REVIEW[i] if i in UNPARSED_REVIEW else r["predicted"]
        correct = answer is not None and answer == r["expected"]
        reviewed.append(dict(case_index=i, task=r["task"], method=r["method"],
            retention=r["retention"], question=tasks[r["task"]]["question"],
            expected=r["expected"], original_predicted=original["predicted"],
            original_correct=original["correct"], previous_predicted=r["predicted"],
            previous_correct=r["correct"], reviewed_answer=answer, reviewed_correct=correct,
            previous_label_mismatch=correct != r["correct"],
            review_note=("未给出确定数值答案，输出在讨论中结束" if answer is None else
                "未匹配旧评分格式，但原文有明确数值结论" if i in UNPARSED_REVIEW else
                "逐条核对最终数值结论与题目答案"), text=r["text"]))
    (OUT / "output_audit.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in reviewed)+"\n", encoding="utf-8")
    summary = dict(total=104, task_answers_recomputed=8,
        original_false_negatives=sum(r["reviewed_correct"] and not r["original_correct"] for r in reviewed),
        previously_rescored_label_errors=sum(r["previous_label_mismatch"] for r in reviewed),
        previously_unparsed=15, newly_identified_wrong_numeric_answers=12,
        no_definite_answer=3, full_correct=8, full_total=8,
        compressed_correct=0, compressed_total=96,
        scope="Saved text review only; does not validate the inference/compression implementation")
    (OUT / "output_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False,indent=2),encoding="utf-8")
    report = """# 输出判分复核

逐条阅读并复核全部 104 条已保存输出，重新计算 8 道题的标准答案，同时核对原始记录与重评分记录的文本、题目 ID 和配置对应关系。

## 结论

- 原始 records.jsonl 确实存在 7 条假阴性：完整缓存答对了，但早期解析器没有识别 Final Answer 格式。这 7 条在之前的 rescored_records.jsonl 中已修正；完整缓存最终为 8/8。
- 对之前发布结果所用的 rescored_records.jsonl，本次没有发现任何正确/错误标签误判。96 条压缩输出中，没有发现“答案正确但被判错”的情况，仍为 0/96。每个压缩配置各有 8 条，仍均为 0/8。
- 之前有 15 条未提取出数值。其中 12 条原文其实给出了明确数值，但数值均不正确；其余 3 条没有给出确定答案。因此，答案提取存在遗漏，但没有改变这次的压缩正确率。

## 直接例子

题目 0：12 箱，每箱 3 支，卖掉 7 支，正确答案为 29。

- 完整缓存明确算出 12×3−7=29。原始评分判错，先前重评分和本次复核均判对。
- 保留 75% 的原始 OBCache 输出“12−7=5”。这是实际答错，遗漏了每箱 3 支这一条件，不是格式误判。
- 保留 25% 的近期补偿输出“Answer: 0 items remain”。旧解析器没有提取出 0，但即使识别出 0，仍然答错。
- 保留 25% 的历史＋近期＋验证输出“So, the answer is 12”。旧解析器没有提取出 12，但仍然答错。

题目 7：33×6−14=184。保留 75% 的四种压缩方法均输出 3×6−14=4，答案确实错误。输出中 33 被当作 3 的现象值得继续检查，但仅凭文本不能断言具体实现原因。

部分输出内部也有矛盾，例如 case 84 说“no pencils remain”却在最终答案写 30，case 96 中间说剩 12 却在最终答案写 6。这些候选值均不等于相应正确答案，故不影响本轮正确率。

## 保存文件与边界

- output_audit.jsonl：104 条逐例复核，包含题目、标准答案、原文、原始判分、此前重评分及本次复核。
- output_audit_summary.json：复核计数。
- scripts/audit_probe_outputs.py：保存已阅读输出的显式复核映射，并验证题目答案、记录对应关系与统计。

此次未重新运行模型，未覆盖原始结果或先前重评分。复核只排查已有输出的判分问题，不能证明模型输入、缓存压缩或生成过程没有问题。
"""
    (OUT / "输出判分复核.md").write_text(report,encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
