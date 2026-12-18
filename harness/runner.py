"""Discovers every task under tasks/, runs its grade.py, and prints + writes a pass/fail
report. This is the "verify the implementation satisfies objective correctness and
performance requirements" piece: one command, one report, no manual inspection."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "tasks"


def discover_task_names() -> list[str]:
    return sorted(
        p.name
        for p in TASKS_DIR.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "grade.py").exists()
    )


def run_all() -> dict:
    sys.path.insert(0, str(ROOT))
    results = []
    for name in discover_task_names():
        mod = importlib.import_module(f"tasks.{name}.grade")
        result = mod.grade()
        results.append(result)

    report = {
        "tasks": results,
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
    }
    return report


def print_report(report: dict) -> None:
    for r in report["tasks"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {r['task']}")
        for check_name, check in r["checks"].items():
            mark = "ok" if check["pass"] else "FAIL"
            print(f"    - {check_name}: {mark}")
    print()
    print(f"{report['passed']}/{report['total']} tasks passed")


if __name__ == "__main__":
    report = run_all()
    print_report(report)
    out_path = ROOT / "report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out_path}")
    sys.exit(0 if report["failed"] == 0 else 1)
