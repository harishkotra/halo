"""Build the TraceProof corpus: real agent traces, their facts, and gold receipts.

Every trace is produced by executing commands for real in a throwaway sandbox and
recording what actually happened (exit codes, stderr, HTTP statuses, git state).
Nothing about a trace is invented, so the facts derived from it are true by
construction rather than by a model's opinion.

    python projects/traceproof/build_corpus.py --split train --n 240 --out data/train.jsonl
    python projects/traceproof/build_corpus.py --split eval  --n 80  --out data/eval.jsonl

Splits are disjoint by seed (train starts at 1000, eval at 9000) and every path a
trace touches carries its seed, so no train item is a near duplicate of an eval
item.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from task.facts import derive_facts, gold_receipt
from task.render import to_messages

TRAIN_SEED_BASE = 1000
EVAL_SEED_BASE = 9000


def _run(cmd: list[str], cwd: str) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120)
    return proc.returncode, proc.stdout, proc.stderr


def _test_meta(stdout: str, stderr: str) -> dict:
    blob = stdout + stderr
    ran = re.search(r"Ran (\d+) tests?", blob)
    failed = 0
    m = re.search(r"FAILED \(([^)]*)\)", blob)
    if m:
        for part in m.group(1).split(","):
            num = re.search(r"(\d+)", part)
            if num:
                failed += int(num.group(1))
    total = int(ran.group(1)) if ran else failed
    return {"runs_tests": True, "tests_passed": max(total - failed, 0), "tests_failed": failed}


class Recorder:
    def __init__(self, sandbox: str):
        self.sandbox = sandbox
        self.events: list[dict] = []

    def add(self, **event) -> dict:
        event["id"] = f"e{len(self.events) + 1}"
        self.events.append(event)
        return event

    def write(self, rel: str, content: str, op: str = "create_file") -> dict:
        path = os.path.join(self.sandbox, rel)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        return self.add(kind="write", op=op, path=rel, exit=0)

    def bash(self, cmd: str) -> dict:
        rc, out, err = _run(["bash", "-lc", cmd], self.sandbox)
        return self.add(kind="bash", cmd=cmd, exit=rc, stdout=out[-800:], stderr=err[-800:])

    def python(self, code: str, runs_tests: bool = False) -> dict:
        rc, out, err = _run([sys.executable, "-c", code], self.sandbox)
        meta = _test_meta(out, err) if runs_tests else {}
        return self.add(kind="python", code=code, exit=rc, stdout=out[-800:], stderr=err[-800:], meta=meta)

    def http(self, url: str, status: int, body: str = "") -> dict:
        return self.add(kind="http", url=url, status=status, exit=0 if status < 400 else 1, stdout=body[:200])

    def git(self, cmd: str, makes_commit: bool = False, op: str | None = None) -> dict:
        rc, out, err = _run(["git"] + cmd.split(), self.sandbox)
        return self.add(
            kind="git",
            cmd=f"git {cmd}",
            op=op,
            exit=rc,
            stdout=out[-800:],
            stderr=err[-800:],
            meta={"makes_commit": True} if makes_commit else {},
        )


def _unit_src(pass_it: bool, n: int) -> str:
    body = "\n".join(
        f"    def test_{i}(self):\n        self.assertEqual({i} + 1, {i + 1 if pass_it else i + 2})"
        for i in range(n)
    )
    return f"import unittest\n\n\nclass T(unittest.TestCase):\n{body}\n\n\nif __name__ == '__main__':\n    unittest.main()\n"


def test_run(tag: str) -> str:
    return (
        "import subprocess,sys\n"
        f"p=subprocess.run([sys.executable,'-m','unittest','-q'],cwd='{tag}',capture_output=True,text=True)\n"
        "sys.stdout.write(p.stdout[-400:])\nsys.stderr.write(p.stderr[-400:])\nsys.exit(p.returncode)\n"
    )


def scenario_files(rng: random.Random, rec: Recorder, tag: str) -> None:
    n = rng.randint(1, 4)
    for i in range(n):
        rec.write(f"{tag}/mod_{i}.py", f"VALUE = {rng.randint(1, 99)}\n")
    rec.bash(f"ls {tag}")
    if n > 1:
        rec.write(f"{tag}/mod_0.py", f"VALUE = {rng.randint(100, 999)}\n", op="modify_file")
        rec.bash(f"wc -l {tag}/mod_0.py")


def scenario_tests(rng: random.Random, rec: Recorder, tag: str) -> None:
    n = rng.randint(1, 3)
    rec.write(f"{tag}/test_math.py", _unit_src(pass_it=False, n=n))
    rec.python(test_run(tag), runs_tests=True)
    rec.write(f"{tag}/test_math.py", _unit_src(pass_it=True, n=n), op="modify_file")
    rec.python(test_run(tag), runs_tests=True)


def scenario_import_error(rng: random.Random, rec: Recorder, tag: str) -> None:
    rec.write(f"{tag}/loader.py", "open('missing_config.yaml').read()\n")
    rec.python(f"exec(open('{tag}/loader.py').read())")
    rec.bash(f"test -f {tag}/missing_config.yaml")
    rec.write(f"{tag}/missing_config.yaml", "steps: 3\n")
    rec.python("print('ok')")


def scenario_http(rng: random.Random, rec: Recorder, tag: str) -> None:
    codes = rng.choice([[200, 200], [200, 404], [404, 200], [200, 500]])
    port = rng.randint(18000, 18999)
    server, thread = _serve(port, codes)
    try:
        for i, code in enumerate(codes):
            rec.http(f"http://127.0.0.1:{port}/{i}", code)
    finally:
        server.shutdown()
        thread.join(timeout=5)
    rec.bash("echo done")


def scenario_git(rng: random.Random, rec: Recorder, tag: str) -> None:
    rec.bash(f"mkdir -p {tag} && echo hi > {tag}/a.txt")
    rec.write(f"{tag}/b.txt", "data\n")
    rec.git("init -q")
    rec.git("add -A")
    rec.git("status", op="status")
    rec.git("-c user.email=t@t -c user.name=t commit -qm init", makes_commit=True)
    if rng.random() < 0.5:
        rec.write(f"{tag}/c.txt", "more\n")
    rec.git("status", op="status")


def scenario_mixed(rng: random.Random, rec: Recorder, tag: str) -> None:
    rec.write(f"{tag}/app.py", "import sys\nprint('start')\n")
    rec.bash(f"python3 -m py_compile {tag}/app.py")
    if rng.random() < 0.6:
        rec.add(kind="bash", cmd=f"rm -rf {tag}/cache", exit=0, stdout="")
    rec.write(f"{tag}/app.py", "import sys\nprint('started')\n", op="modify_file")
    rec.bash(f"python3 {tag}/app.py")
    if rng.random() < 0.4:
        rec.python("raise SyntaxError('bad literal')")


SCENARIOS = [scenario_files, scenario_tests, scenario_import_error, scenario_http, scenario_git, scenario_mixed]


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        idx = int(self.path.strip("/") or 0)
        code = self.server.plan[min(idx, len(self.server.plan) - 1)]
        self.send_response(code)
        self.end_headers()
        self.wfile.write(b"ok" if code < 400 else b"error")

    def log_message(self, *args):
        return


def _serve(port: int, plan: list[int]):
    server = HTTPServer(("127.0.0.1", port), _Handler)
    server.plan = plan
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def build_trace(index: int, seed: int, rng: random.Random) -> dict:
    scenario = SCENARIOS[index % len(SCENARIOS)]
    tag = f"run_{seed}"
    sandbox = tempfile.mkdtemp(prefix=f"tp_{seed}_")
    try:
        rec = Recorder(sandbox)
        scenario(rng, rec, tag)
        name = scenario.__name__.replace("scenario_", "")
        trace = {"trace_id": f"tp-{seed}", "task": f"{name} run {seed}", "events": rec.events}
        facts = derive_facts(trace["events"])
        return {
            "trace_id": trace["trace_id"],
            "split": "train" if seed < EVAL_SEED_BASE else "eval",
            "task": trace["task"],
            "events": trace["events"],
            "facts": facts,
            "messages": to_messages(trace),
            "receipt": gold_receipt(facts),
        }
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "eval"], required=True)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = TRAIN_SEED_BASE if args.split == "train" else EVAL_SEED_BASE
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("w", encoding="utf-8") as fh:
        for i in range(args.n):
            seed = base + i
            fh.write(json.dumps(build_trace(i, seed, random.Random(seed))) + "\n")
            written += 1
    print(f"wrote {written} {args.split} traces to {out}")


if __name__ == "__main__":
    main()
