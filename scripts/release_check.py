"""Pre-release check: run before every upload to PyPI.

    python scripts/release_check.py                      # tests + build + clean-venv smoke test
    python scripts/release_check.py --results evals/results/<live-run>.json   # also apply the CI gate

Steps:
1. Unit tests.
2. Build sdist + wheel into dist/ (``python -m build``) and ``twine check`` them.
3. Install the wheel into a fresh virtualenv and use it like a stranger would: import, version,
   packaged core suites, the ``ic`` CLI, an offline classify and an offline eval of the example project.
4. Optionally apply evals/gates.yaml to a live eval run.
Exits non-zero on the first failure.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], **kw) -> str:
    print("$", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=kw.pop("cwd", ROOT), capture_output=True, text=True, **kw)
    if proc.returncode:
        print(proc.stdout[-3000:], proc.stderr[-3000:], sep="\n")
        sys.exit(f"FAILED: {' '.join(cmd)}")
    return proc.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", help="live eval results JSON to gate")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()

    version = re.search(r'__version__ = "([^"]+)"', (ROOT / "src/intent_classify/_version.py").read_text()).group(1)
    print(f"== intent-classify {version}")
    for path in ("pyproject.toml", "NOTICE"):
        if "AUTHOR_NAME" in (ROOT / path).read_text(encoding="utf-8"):
            print(f"WARNING: replace the AUTHOR_NAME placeholder in {path} before publishing")
    if f"## [{version}]" not in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"):
        sys.exit(f"FAILED: CHANGELOG.md has no '## [{version}]' section")

    if not a.skip_tests:
        run([sys.executable, "-m", "pytest", "-q"])

    shutil.rmtree(ROOT / "dist", ignore_errors=True)
    run([sys.executable, "-m", "build"])
    dists = sorted((ROOT / "dist").iterdir())
    wheel = next(p for p in dists if p.suffix == ".whl")
    if f"-{version}-" not in wheel.name:
        sys.exit(f"FAILED: wheel {wheel.name} does not carry version {version}")
    run([sys.executable, "-m", "twine", "check", *map(str, dists)])

    with tempfile.TemporaryDirectory() as tmp:
        env_dir = Path(tmp) / "venv"
        venv.create(env_dir, with_pip=True)
        bindir = env_dir / ("Scripts" if sys.platform == "win32" else "bin")
        py = str(bindir / "python")
        run([py, "-m", "pip", "install", "-q", str(wheel)])
        # Run from the temp dir so the source tree can't shadow the installed package.
        smoke = (
            "import intent_classify as ic;"
            f"assert ic.__version__ == {version!r}, ic.__version__;"
            "from intent_classify.evals.dataset import core_suite_paths;"
            "assert all(p.is_file() for p in core_suite_paths());"
            "print('import ok', ic.__version__)"
        )
        print(run([py, "-c", smoke], cwd=tmp).strip())
        ic_cli = str(bindir / "ic")
        run([ic_cli, "--help"], cwd=tmp)
        project = str(ROOT / "projects" / "shopease.yaml")
        out = run([ic_cli, "classify", "--project", project, "--llm", "none", "where is order 55120?"], cwd=tmp)
        assert '"shipments.track"' in out, "offline classify did not plan shipments.track"
        run(
            [ic_cli, "eval", "--project", project, "--datasets", str(ROOT / "evals/datasets/shopease_intents.jsonl"),
             "--systems", "rules,embeddings", "--llm", "none", "--out", str(Path(tmp) / "results")],
            cwd=tmp,
        )
        print("clean-venv smoke test ok")

    if a.results:
        run([sys.executable, "-m", "intent_classify", "gate", a.results, "--gates", "evals/gates.yaml"])

    print(f"\nREADY: upload with  python -m twine upload dist/*   ({', '.join(p.name for p in dists)})")


if __name__ == "__main__":
    main()
