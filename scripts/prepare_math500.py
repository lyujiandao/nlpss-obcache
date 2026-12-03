"""Download the published MATH-500 test file into this repository, with provenance."""
import hashlib
import json
from pathlib import Path
import requests

root=Path(__file__).resolve().parents[1]/"data/math500"
root.mkdir(parents=True,exist_ok=True)
metadata=requests.get("https://huggingface.co/api/datasets/HuggingFaceH4/MATH-500",timeout=60)
metadata.raise_for_status()
revision=metadata.json()["sha"]
url=f"https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/{revision}/test.jsonl"
response=requests.get(url,timeout=60)
response.raise_for_status()
rows=[json.loads(x) for x in response.text.splitlines()]
assert len(rows)==500 and all("problem" in x and "answer" in x for x in rows)
(root/"test.jsonl").write_bytes(response.content)
(root/"source.json").write_text(json.dumps(dict(dataset="HuggingFaceH4/MATH-500",
    revision=revision,url=url,sha256=hashlib.sha256(response.content).hexdigest(),rows=len(rows)),indent=2))
print(f"MATH-500 saved: {len(rows)} rows, revision {revision}")
