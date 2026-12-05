"""Run every ```python snippet in README.md and docs/book/src/**/*.md.

Each snippet runs in a fresh interpreter from the repo root, so it must be
self-contained (its own imports and inputs). A snippet that cannot run in CI
(needs MuJoCo, a GPU, a trained checkpoint, a long job) is marked with an HTML
comment on the line right above its fence, giving the reason:

    <!-- snippet: skip (needs MuJoCo) -->

Usage: python scripts/check_snippets.py [--list] [files...]
Exit status: 1 if any non-skipped snippet fails.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP = re.compile(r"<!--\s*snippet:\s*skip\b(.*?)-->")


def snippets(path: pathlib.Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "```python":
            start = i + 1
            j = start
            while j < len(lines) and lines[j].strip() != "```":
                j += 1
            prev = lines[i - 1] if i > 0 else ""
            m = SKIP.search(prev)
            yield start, "\n".join(lines[start:j]), (m.group(1).strip() if m else None)
            i = j
        i += 1


def main(argv: list[str]) -> int:
    list_only = "--list" in argv
    files = [pathlib.Path(a) for a in argv if not a.startswith("--")]
    if not files:
        files = [ROOT / "README.md", *sorted((ROOT / "docs/book/src").rglob("*.md"))]
    failed, ran, skipped = [], 0, 0
    for f in files:
        rel = f.resolve().relative_to(ROOT)
        for line, code, skip in snippets(f):
            tag = f"{rel}:{line}"
            if skip is not None:
                skipped += 1
                print(f"SKIP {tag} {skip}")
                continue
            if list_only:
                print(f"RUN  {tag}")
                continue
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
                tmp.write(code)
            t0 = time.monotonic()
            p = subprocess.run([sys.executable, tmp.name], cwd=ROOT, capture_output=True,
                               text=True, timeout=600)
            ran += 1
            dt = time.monotonic() - t0
            if p.returncode == 0:
                print(f"ok   {tag} ({dt:.1f} s)")
            else:
                failed.append(tag)
                print(f"FAIL {tag} ({dt:.1f} s)\n{p.stderr[-1500:]}")
    print(f"\n{ran} ran, {skipped} skipped, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
