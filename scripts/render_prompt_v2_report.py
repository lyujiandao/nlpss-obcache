"""Render the completed Markdown comparison using the existing Chinese PDF layout."""
from pathlib import Path
from scripts.build_probe_reports import make_pdf

root = Path(__file__).resolve().parents[1]
folder = root / "reports/probe_guided_qwen06b_prompt_v2"
sections = []
heading, lines = None, []


def flush():
    if heading is not None and any(x.strip() for x in lines):
        sections.append((heading,"\n\n".join(x for x in lines if x)))


for line in (folder/"REPORT.md").read_text(encoding="utf-8").splitlines():
    if line.startswith("# "):
        continue
    if line.startswith("## "):
        flush()
        heading, lines = line[3:], []
    elif line.startswith("|"):
        if any(x.strip() for x in lines):
            flush()
            heading, lines = "结果对照", []
        if set(line.replace("|", "").replace("-", "")):
            if not sections or sections[-1][0] != "结果表":
                sections.append(("结果表", []))
            sections[-1][1].append(line.strip("|").split("|"))
    else:
        lines.append(line)
flush()
make_pdf(folder/"实验报告.pdf", "提示词与输出筛查：复验报告",sections)
print(folder/"实验报告.pdf")
