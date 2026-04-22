"""
run_all.py — Execute every example script in order. Useful for verifying
that your environment is configured correctly and that all features work.

Run:
    python run_all.py
    python run_all.py --only 01 05 09        # run specific ones
    python run_all.py --skip 17 18           # skip long-running ones
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"


def list_examples() -> list[Path]:
    return sorted(EXAMPLES_DIR.glob("[0-9][0-9]_*.py"))


def run_one(path: Path) -> tuple[int, float]:
    t0 = time.perf_counter()
    print("\n" + "=" * 75)
    print(f"▶ Running {path.name}")
    print("=" * 75)
    rc = subprocess.call([sys.executable, str(path)])
    dt = time.perf_counter() - t0
    status = "OK" if rc == 0 else f"FAIL (rc={rc})"
    print(f"\n  -> {status} in {dt:.1f}s")
    return rc, dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    metavar="NN",
                    help="Run only examples whose prefix matches (e.g., 01 05).")
    ap.add_argument("--skip", nargs="*", default=None,
                    metavar="NN",
                    help="Skip examples whose prefix matches.")
    args = ap.parse_args()

    examples = list_examples()
    if args.only:
        examples = [p for p in examples
                    if any(p.name.startswith(f"{n}_") for n in args.only)]
    if args.skip:
        examples = [p for p in examples
                    if not any(p.name.startswith(f"{n}_") for n in args.skip)]

    if not examples:
        print("No example scripts matched the filters.")
        return

    print(f"Will run {len(examples)} example(s):")
    for p in examples:
        print(f"  - {p.name}")

    summary: list[tuple[str, str, float]] = []
    for p in examples:
        rc, dt = run_one(p)
        summary.append((p.name, "OK" if rc == 0 else "FAIL", dt))

    print("\n" + "=" * 75)
    print("Summary")
    print("=" * 75)
    for name, status, dt in summary:
        print(f"  [{status:<4}] {name:<40} {dt:6.1f}s")

    failed = sum(1 for _, s, _ in summary if s != "OK")
    print(f"\n{len(summary) - failed} passed, {failed} failed, "
          f"total {sum(d for _, _, d in summary):.1f}s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
