"""Regression cases for missed answers and dangerous numeric-prefix matches."""
import json
from pathlib import Path
from evaluation.answer_screening import screen_answer

fixtures = [
    ("**Final Answer:** 29.",29), ("FINAL: -5",-5),
    ("Answer: 0 items remain.",0), ("The answer is **12**.",12),
    (r"\boxed{29}",29), ("The answer is 1,000,000.",1000000),
    ("29",29), ("FINAL: 2.5",None), ("FINAL: 2/3",None),
    ("FINAL: 2\nFINAL: 3",None), ("There are 29 boxes and 7 pencils.",None),
    ("Answer: 3\nFINAL: 2",None),
    ("FINAL: 29\nBut there are no pencils left.",None),
    ("FINAL:",None),
]
for text, expected in fixtures:
    assert screen_answer(text)["answer"] == expected, (text,screen_answer(text))
assert screen_answer("FINAL: 29",truncated=True)["status"] == "needs_review"
root = Path("results/probe_guided_qwen06b_pilot")
records = [json.loads(x) for x in (root/"records.jsonl").read_text().splitlines()]
screens = [screen_answer(r["text"]) for r in records]
assert sum(s["answer"]==r["expected"] for s,r in zip(screens,records)) == 8
assert sum(s["status"]=="needs_review" for s in screens) == 4
print("15 regression checks passed; old 104 outputs: 8 correct, 4 flagged for review")
