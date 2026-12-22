"""Merge this run's archive files with the newest ones on origin/main, keeping every record from both sides.

Two runs can overlap (a timer run next to a chained run). Both append to the same day file, so a normal
rebase conflicts. Here each file becomes: every line from origin/main plus every line from this run,
without duplicates, sorted by the record's "ts".
"""
import json
import subprocess
import sys
from pathlib import Path


def ts(line):
    try:
        return json.loads(line).get("ts", "")
    except Exception:
        return ""


def main(ref):
    for p in sorted(Path("data/archive").glob("*_flow_*.jsonl")):
        mine = [l.strip() for l in p.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        try:
            theirs = subprocess.run(["git", "show", "%s:%s" % (ref, p.as_posix())], capture_output=True, text=True, check=True).stdout
            theirs = [l.strip() for l in theirs.splitlines() if l.strip()]
        except subprocess.CalledProcessError:
            theirs = []
        seen, out = set(), []
        for l in theirs + mine:
            if l in seen:
                continue
            seen.add(l)
            out.append(l)
        out.sort(key=ts)
        p.write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "origin/main")
