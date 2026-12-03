"""Conservative integer-answer extraction, independent of the reference answer."""
import re

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)"
END = r"(?![\d,/]|\.\d|\s*/)(?=$|\s|[。.!;:])"


def screen_answer(text, truncated=False):
    clean = re.sub(r"[*`$]", "", text).strip()
    # A comma must be a thousands separator; decimals/fractions are not integers.
    patterns = [
        ("final_marker", rf"\b(?:FINAL|FINAL ANSWER)\s*:\s*({NUMBER}){END}"),
        ("boxed", rf"\\boxed\{{\s*({NUMBER})\s*\}}"),
        ("answer_statement", rf"\b(?:the\s+)?answer\s*(?:is|:)\s*({NUMBER}){END}"),
    ]
    source, candidates = None, []
    for name, pattern in patterns:
        found = re.findall(pattern, clean, flags=re.I)
        if found:
            source = source or name
            candidates.extend(int(x.replace(",", "")) for x in found)
    if not candidates and re.fullmatch(NUMBER, clean):
        source, candidates = "integer_only", [int(clean.replace(",", ""))]
    reasons = []
    if not candidates:
        reasons.append("no_explicit_integer_answer")
    if len(set(candidates)) > 1:
        reasons.append("conflicting_answers")
    if source == "final_marker" and not re.search(patterns[0][1], clean.splitlines()[-1], re.I):
        reasons.append("final_marker_not_on_last_line")
    if len(re.findall(r"\b(?:FINAL|FINAL ANSWER)\s*:", clean, re.I)) > len(re.findall(patterns[0][1], clean, re.I)):
        reasons.append("unparsed_final_marker")
    # A later empty FINAL is incomplete even if an earlier answer was present.
    if re.search(r"\b(?:FINAL|FINAL ANSWER)\s*:\s*$", clean, re.I):
        reasons.append("unfinished_final_marker")
    if truncated:
        reasons.append("generation_limit_reached")
    value = candidates[-1] if candidates and not reasons else None
    return dict(status="needs_review" if reasons else "parsed", answer=value,
                source=source, candidates=candidates, reasons=reasons,
                strict_final_line=bool(re.fullmatch(r"FINAL: [+-]?\d+", text.strip().splitlines()[-1] if text.strip() else "")))


def summarize_screening(records):
    groups = []
    for method, retention in sorted({(r["method"],r["retention"]) for r in records}):
        rows = [r for r in records if (r["method"],r["retention"])==(method,retention)]
        pending = sum(r["correct"] is None for r in rows)
        correct = sum(r["correct"] is True for r in rows)
        groups.append(dict(method=method,retention=retention,n=len(rows),
            confirmed_correct=correct,pending_review=pending,
            accuracy=None if pending else correct/len(rows),
            accuracy_lower_bound=correct/len(rows),accuracy_upper_bound=(correct+pending)/len(rows)))
    return groups
