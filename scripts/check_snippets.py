"""Run every ```python snippet in README.md and docs/book/src/**/*.md.

The snippets of one page run IN ORDER in one shared namespace, like a reader
typing them into one session. Each page runs in a fresh interpreter, in a
throwaway directory that is also $HOME, holding:

  robot.urdf   a copy of oracle/fixtures/robots/showcase6.urdf (6-dof, inertial)
  oracle/      a link to the repo's oracle/ (fixture paths in the docs resolve)

Two HTML comments (invisible in the rendered book) adapt a page:

  <!-- snippet-setup
  seed = [0.0] * 6            # code run before the page's first snippet:
  -->                         # defines what the prose assumes exists

  <!-- snippet: skip (needs a trained checkpoint) -->
  ```python                   # on the line right above a fence: not run

A page stops at its first failing snippet (later ones would only fail on
names it never defined).

Usage: python scripts/check_snippets.py [--list] [files...]
Exit status 1 if any snippet that was run failed.
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP = re.compile(r"<!--\s*snippet:\s*skip\b(.*?)-->")
SETUP = re.compile(r"<!--\s*snippet-setup\s*\n(.*?)-->", re.S)

# Runs inside the page's interpreter: exec each snippet in one namespace and
# report per snippet. Reads a JSON list of [tag, code] from argv[1].
DRIVER = textwrap.dedent(
    """
    import json, sys, traceback
    items = json.load(open(sys.argv[1]))
    ns = {"__name__": "__main__"}
    for tag, code in items:
        try:
            exec(compile(code, tag, "exec"), ns)
        except BaseException:
            print("FAIL " + tag, flush=True)
            traceback.print_exc(limit=3)
            sys.exit(1)
        print("ok   " + tag, flush=True)
    """
)


def page(path: pathlib.Path):
    """-> (setup code, [(line, code, skip_reason_or_None)])"""
    text = path.read_text(encoding="utf-8")
    setup = "\n".join(m.group(1) for m in SETUP.finditer(text))
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        if lines[i].strip() == "```python":
            j = i + 1
            while j < len(lines) and lines[j].strip() != "```":
                j += 1
            m = SKIP.search(lines[i - 1]) if i > 0 else None
            out.append((i + 2, "\n".join(lines[i + 1 : j]), m.group(1).strip() if m else None))
            i = j
        i += 1
    return setup, out


def run_page(rel: str, setup: str, snippets) -> bool:
    import json

    items = [[f"{rel}:setup", setup]] if setup.strip() else []
    items += [[f"{rel}:{line}", code] for line, code, skip in snippets if skip is None]
    with tempfile.TemporaryDirectory(prefix="snippets-") as tmp:
        work = pathlib.Path(tmp)
        shutil.copy(ROOT / "oracle/fixtures/robots/showcase6.urdf", work / "robot.urdf")
        os.symlink(ROOT / "oracle", work / "oracle")
        (work / "items.json").write_text(json.dumps(items))
        (work / "driver.py").write_text(DRIVER)
        env = {**os.environ, "HOME": str(work), "MPLBACKEND": "Agg"}
        p = subprocess.run([sys.executable, str(work / "driver.py"), str(work / "items.json")],
                           cwd=work, env=env, capture_output=True, text=True, timeout=900)
    print(p.stdout, end="")
    if p.returncode != 0:
        print(textwrap.indent(p.stderr[-2000:], "    "))
    return p.returncode == 0


def main(argv: list[str]) -> int:
    list_only = "--list" in argv
    files = [pathlib.Path(a).resolve() for a in argv if not a.startswith("--")]
    if not files:
        files = [ROOT / "README.md", *sorted((ROOT / "docs/book/src").rglob("*.md"))]
    failed, ran, skipped = [], 0, 0
    for f in files:
        rel = str(f.relative_to(ROOT))
        setup, snippets = page(f)
        if not snippets:
            continue
        for line, _, skip in snippets:
            if skip is not None:
                skipped += 1
                print(f"skip {rel}:{line} {skip}")
        todo = [s for s in snippets if s[2] is None]
        if not todo:
            continue
        ran += len(todo)
        if list_only:
            print("\n".join(f"run  {rel}:{line}" for line, _, _ in todo))
            continue
        if not run_page(rel, setup, snippets):
            failed.append(rel)
    print(f"\n{ran} snippet(s) to run, {skipped} skipped; pages failing: {len(failed)}")
    for rel in failed:
        print(f"  {rel}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
