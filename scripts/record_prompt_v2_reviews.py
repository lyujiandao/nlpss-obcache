"""Persist explicit case-by-case reading decisions, without reference-based inference."""
import hashlib
import json
from pathlib import Path
from evaluation.answer_screening import screen_answer

root = Path(__file__).resolve().parents[1]/"results/probe_guided_qwen06b_prompt_v2"
# Values transcribed from inspected output text, not computed from task answers.
reviewed = {
    0:29, 1:2, 2:0, 3:None, 4:0, 9:12, 10:12, 11:12, 12:12,
    13:52, 15:0, 16:0, 17:0, 19:10, 20:10, 22:15, 23:15, 24:15, 25:15,
    26:81, 27:12, 28:0, 29:0, 30:0, 32:12, 33:12, 34:12,
    35:9, 36:9, 37:12, 38:12, 39:116, 40:None, 41:0, 44:None,
    45:12, 46:12, 49:10, 50:10, 52:61, 53:None, 54:0, 56:None,
    61:13, 62:12, 63:13, 64:13, 65:96, 66:1900, 67:0, 69:0,
    71:None, 73:None, 76:15,
    79:None, 80:0, 81:None, 82:0, 83:5, 85:20,
    86:20, 87:17, 88:10, 89:17, 90:17, 91:184, 92:290, 93:0, 94:None, 96:18,
    101:21, 102:21,
}
conflicts = {44,71,73}
rows = [json.loads(x) for x in (root/"records.jsonl").read_text().splitlines()]
decisions = {}
missing = []
for i,r in enumerate(rows):
    s = screen_answer(r["text"], r["truncated"])
    if s["status"] != "needs_review":
        continue
    if i not in reviewed:
        missing.append(i)
        continue
    answer = reviewed[i]
    if i in conflicts:
        status = "conflicting_answers"
        note = "开头 FINAL 写 12，但后文明确说全部卖出、没有剩余；没有一致的末尾定稿答案。"
    elif answer is None:
        status = "no_definite_answer"
        note = "输出达到长度上限，在重复内容中结束，没有完成最终结论；不从题目或参考答案补全。"
    else:
        status = "numeric_answer"
        note = ("前后 FINAL 候选不同；末尾明确完成的 FINAL 与该段推理结论一致，采用末尾数值。"
                if "conflicting_answers" in s["reasons"] else
                "FINAL 不在最后一行；已阅读后文，其明确结论仍为该数值，没有另一确定最终答案。")
    decisions[str(i)] = dict(answer=answer,status=status,note=note,
        text_sha256=hashlib.sha256(r["text"].encode()).hexdigest())
(root/"review_decisions.json").write_text(json.dumps(decisions,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(dict(reviewed=len(decisions),missing=missing),ensure_ascii=False))
