import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a system benchmark suite.")
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None, help="Optional run names to execute.")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _run_system(config_path: Path, output_dir: Path) -> None:
    command = [
        sys.executable,
        "run_system.py",
        "--config",
        str(config_path),
        "--output-dir",
        str(output_dir),
    ]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    (output_dir / "stdout.txt").parent.mkdir(parents=True, exist_ok=True)
    (output_dir / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (output_dir / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        (output_dir / "failed.json").write_text(
            json.dumps(
                {
                    "returncode": completed.returncode,
                    "config": str(config_path),
                    "stderr_tail": completed.stderr[-2000:],
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def _read_result(output_dir: Path) -> dict:
    if (output_dir / "failed.json").exists():
        failed = _load_json(output_dir / "failed.json")
        return {
            "failed": True,
            "failure": failed.get("stderr_tail", "").splitlines()[-1] if failed.get("stderr_tail") else "failed",
            "candidate_events": 0,
            "positive_candidate_events": 0,
            "mean_precision": 0.0,
            "mean_recall": 0.0,
            "mean_f1": 0.0,
            "best_split": 0.0,
            "best_f1": 0.0,
            "best_precision": 0.0,
            "best_recall": 0.0,
            "best_latency": None,
            "total_seconds": 0.0,
        }
    run_config = _load_json(output_dir / "run_config.json")
    metrics = _load_json(output_dir / "metrics.json")
    summary = run_config["summary_metrics"]
    return {
        "candidate_events": run_config["candidate_events"],
        "positive_candidate_events": run_config["positive_candidate_events"],
        "mean_precision": summary["mean_precision"],
        "mean_recall": summary["mean_recall"],
        "mean_f1": summary["mean_f1"],
        "best_split": summary["best_split"],
        "best_f1": summary["best_f1"],
        "best_precision": metrics["precision"],
        "best_recall": metrics["recall"],
        "best_latency": metrics["median_detection_latency_samples"],
        "total_seconds": run_config["total_seconds"],
        "failed": False,
        "failure": "",
    }


def _write_outputs(suite_output: Path, rows: list[dict]) -> None:
    suite_output.mkdir(parents=True, exist_ok=True)
    csv_path = suite_output / "results.csv"
    fieldnames = [
        "name",
        "candidate_events",
        "positive_candidate_events",
        "mean_precision",
        "mean_recall",
        "mean_f1",
        "best_split",
        "best_f1",
        "best_precision",
        "best_recall",
        "best_latency",
        "total_seconds",
        "failed",
        "failure",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Suite Results",
        "",
        "| Run | Candidates | Pos Cand. | Mean P | Mean R | Mean F1 | Best F1 | Best P | Best R | Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['candidate_events']} | {row['positive_candidate_events']} | "
            f"{row['mean_precision']:.4f} | {row['mean_recall']:.4f} | {row['mean_f1']:.4f} | "
            f"{row['best_f1']:.4f} | {row['best_precision']:.4f} | {row['best_recall']:.4f} | {row['best_latency']} |"
        )
    (suite_output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    suite_path = args.suite if args.suite.is_absolute() else ROOT / args.suite
    suite = _load_json(suite_path)
    suite_name = suite["suite_name"]
    suite_output = ARTIFACTS / "suites" / suite_name
    suite_output.mkdir(parents=True, exist_ok=True)

    rows = []
    started = time.time()
    for run in suite["runs"]:
        name = run["name"]
        if args.only and name not in args.only:
            continue
        config_path = ROOT / run["config"]
        output_dir = suite_output / name
        if not args.skip_existing or not (output_dir / "run_config.json").exists():
            print(f"[suite] running {name}: {config_path}")
            _run_system(config_path, output_dir)
        result = _read_result(output_dir)
        result["name"] = name
        rows.append(result)

    rows = sorted(rows, key=lambda row: row["mean_f1"], reverse=True)
    _write_outputs(suite_output, rows)
    (suite_output / "suite_config.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")
    print(f"Suite complete: {suite_name}")
    print(f"Output: {suite_output}")
    print(f"Elapsed seconds: {time.time() - started:.1f}")
    for row in rows:
        print(f"{row['name']}: mean_f1={row['mean_f1']:.4f}, best_f1={row['best_f1']:.4f}")


if __name__ == "__main__":
    main()
