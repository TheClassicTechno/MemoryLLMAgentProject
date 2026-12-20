import json, subprocess, concurrent.futures
from pathlib import Path
import urllib.request

Path("inputs").mkdir(exist_ok=True)
rev = "e3e9b39115b02346824c70d349350de738f8be41"
d = json.load(
    urllib.request.urlopen(
        "https://huggingface.co/api/datasets/Salesforce/ConvoMem/revision/" + rev
    )
)
assert d["sha"] == rev


def fetch(s):
    p = Path("inputs") / s.split("/")[-1]
    if not p.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "60",
                "https://huggingface.co/datasets/Salesforce/ConvoMem/resolve/"
                + d["sha"]
                + "/"
                + s,
                "-o",
                str(p),
            ],
            check=True,
        )
    json.load(p.open())


with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(
        pool.map(
            fetch,
            [
                s["rfilename"]
                for s in d["siblings"]
                if s["rfilename"].startswith(
                    "core_benchmark/evidence_questions/user_evidence/1_evidence/"
                )
            ],
        )
    )
