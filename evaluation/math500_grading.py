"""Balanced boxed extraction plus Math-Verify; ambiguous outputs stay ungraded."""
import re
import sys
from pathlib import Path

runtime=Path(__file__).resolve().parents[1]/".runtime/math_grader"
if runtime.exists():
    sys.path.insert(0,str(runtime))
from math_verify import parse,verify


def boxed_answers(text):
    result=[]
    for match in re.finditer(r"\\boxed\s*\{",text):
        depth,start=1,match.end()
        for index in range(start,len(text)):
            if text[index]=="{": depth+=1
            elif text[index]=="}": depth-=1
            if depth==0:
                result.append(text[start:index].strip())
                break
    return result


def normalized(text):
    return re.sub(r"\s+","",text.replace(r"\left","").replace(r"\right","").replace(r"\dfrac",r"\frac"))


def grade_math(text,gold,truncated=False):
    answers=boxed_answers(text)
    source="boxed"
    if not answers:
        answers=re.findall(r"(?im)^\s*\**FINAL(?: ANSWER)?\s*:\s*(.+?)\s*$",text)
        source="final_line"
    reasons=[]
    if not answers: reasons.append("no_explicit_final_answer")
    if truncated: reasons.append("generation_limit_reached")
    if text.count(r"\boxed")>len(boxed_answers(text)):
        reasons.append("unclosed_box")
    if len({normalized(x) for x in answers})>1:
        reasons.append("multiple_distinct_final_answers")
    answer=answers[-1] if answers else None
    correct=None
    if not reasons:
        if normalized(answer)==normalized(gold):
            correct=True
        else:
            try:
                target=parse("$"+gold+"$",fallback_mode="no_fallback")
                prediction=parse("$"+answer+"$",fallback_mode="no_fallback")
                if not target or not prediction:
                    reasons.append("expression_parse_failed")
                else:
                    correct=bool(verify(target,prediction))
            except Exception as exc:
                reasons.append("grader_error:"+type(exc).__name__)
    return dict(status="needs_review" if reasons else "graded",answer=answer,source=source,
                candidates=answers,correct=correct if not reasons else None,reasons=reasons)
