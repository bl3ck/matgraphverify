"""Command-line interface for MatGraphVerify & MatPhysBench."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from matgraphverify.benchmark import (
    build_matphysbench_v1,
    evaluate_matphysbench,
    save_benchmark_cases,
)
from matgraphverify.paper_eval import run_paper_suite
from matgraphverify.schemas import ExtractedRecord
from matgraphverify.server import serve_ui
from matgraphverify.train import train_and_calibrate
from matgraphverify.verifier import MatGraphVerifier


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="matgraphverify")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train-benchmark", help="Train GNN, calibrate, and run MatPhysBench")
    p_train.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p_train.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoint"))
    p_train.add_argument("--report-dir", type=Path, default=Path("reports"))
    p_train.add_argument("--max-samples", type=int, default=8000)
    p_train.add_argument("--epochs", type=int, default=18)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--max-bench-clean", type=int, default=240)
    p_train.add_argument("--seed", type=int, default=42)

    p_verify = sub.add_parser("verify", help="Verify an ExtractedRecord JSON file")
    p_verify.add_argument("input_json", type=Path)
    p_verify.add_argument("--checkpoint-dir", type=Path, default=None)

    p_serve = sub.add_parser("serve", help="Launch local MatGraphVerify web UI")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoint"))
    p_serve.add_argument("--report-dir", type=Path, default=Path("reports"))

    p_paper = sub.add_parser("paper-eval", help="Run full-dataset paper suite and figures")
    p_paper.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p_paper.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoint"))
    p_paper.add_argument("--report-dir", type=Path, default=Path("reports"))
    p_paper.add_argument("--figures-dir", type=Path, default=Path("paper/figures"))
    p_paper.add_argument("--max-samples", type=int, default=None)
    p_paper.add_argument("--epochs", type=int, default=16)
    p_paper.add_argument("--batch-size", type=int, default=128)
    p_paper.add_argument("--max-bench-clean", type=int, default=400)
    p_paper.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 13])

    args = parser.parse_args(argv)

    if args.command == "train-benchmark":
        summary, test_samples, test_exp = train_and_calibrate(
            raw_dir=args.raw_dir,
            checkpoint_dir=args.checkpoint_dir,
            max_samples=args.max_samples,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        verifier = MatGraphVerifier.from_checkpoint(args.checkpoint_dir)
        cases = build_matphysbench_v1(
            test_samples,
            test_exp,
            max_clean=args.max_bench_clean,
            seed=args.seed,
        )
        save_benchmark_cases(cases, args.report_dir / "matphysbench_v1.jsonl")
        results = evaluate_matphysbench(cases, verifier)
        report = {
            "training": {
                **asdict(summary),
                "checkpoint_dir": str(summary.checkpoint_dir),
            },
            "benchmark": results,
        }
        args.report_dir.mkdir(parents=True, exist_ok=True)
        out_json = args.report_dir / "matphysbench_v1_results.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "verify":
        payload = json.loads(args.input_json.read_text(encoding="utf-8"))
        rec = ExtractedRecord.model_validate(payload)
        verifier = (
            MatGraphVerifier.from_checkpoint(args.checkpoint_dir)
            if args.checkpoint_dir
            else MatGraphVerifier()
        )
        res = verifier.verify(rec)
        print(res.model_dump_json(indent=2))
        return 0

    if args.command == "serve":
        serve_ui(
            host=args.host,
            port=args.port,
            checkpoint_dir=args.checkpoint_dir,
            report_dir=args.report_dir,
        )
        return 0

    if args.command == "paper-eval":
        res = run_paper_suite(
            raw_dir=args.raw_dir,
            checkpoint_dir=args.checkpoint_dir,
            report_dir=args.report_dir,
            figures_dir=args.figures_dir,
            max_samples=args.max_samples,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_bench_clean=args.max_bench_clean,
            seeds=tuple(args.seeds),
        )
        summary = {k: res[k] for k in ("seeds", "multi_seed_summary", "closed_loop")}
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
