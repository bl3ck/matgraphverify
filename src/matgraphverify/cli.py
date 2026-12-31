"""Command-line interface for MatGraphVerify & MatPhysBench."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from matgraphverify.agent_env import (
    EnvTask,
    HeuristicSocraticPolicy,
    LLMSocraticPolicy,
    evaluate_agent_env,
)
from matgraphverify.agent_loop import (
    OpenAICompatibleExtractor,
    build_literature_snippets,
    load_dotenv,
)
from matgraphverify.benchmark import (
    BenchmarkCase,
    build_matphysbench_v1,
    evaluate_matphysbench,
    load_benchmark_cases,
    save_benchmark_cases,
)
from matgraphverify.datasets import (
    load_foundry_exp_bandgaps,
    load_jarvis_dft_3d,
    split_by_reduced_formula,
)
from matgraphverify.llm_judge import (
    DEFAULT_MULTI_JUDGE_MODELS,
    evaluate_llm_judge,
    evaluate_multi_llm_judges,
)
from matgraphverify.paper_eval import run_paper_suite
from matgraphverify.real_bench import (
    collect_real_bench_claims,
    evaluate_real_bench,
    load_real_claims,
    merge_annotations_csv,
    real_claims_to_benchmark_cases,
    save_real_claims,
)
from matgraphverify.schemas import ExtractedRecord
from matgraphverify.server import serve_ui
from matgraphverify.train import train_and_calibrate
from matgraphverify.verifier import MatGraphVerifier


def _load_judge_cases(
    input_path: Path,
    parser: argparse.ArgumentParser,
    max_cases: int | None,
) -> tuple[list[BenchmarkCase], str]:
    raw_lines = input_path.read_text(encoding="utf-8").splitlines()
    first_line = next((ln.strip() for ln in raw_lines if ln.strip()), "")
    if not first_line:
        parser.error(f"Input JSONL {input_path} is empty.")
    sample_obj = json.loads(first_line)
    if "pass1_record" in sample_obj:
        cases = real_claims_to_benchmark_cases(load_real_claims(input_path))
        default_label = "matphysbench_real"
    else:
        cases = load_benchmark_cases(input_path)
        default_label = "matphysbench_v1"
    if max_cases is not None:
        cases = cases[:max_cases]
    return cases, default_label


def _load_verifier(checkpoint_dir: Path | None) -> MatGraphVerifier:
    if checkpoint_dir is not None and (checkpoint_dir / "model_weights.pt").exists():
        return MatGraphVerifier.from_checkpoint(checkpoint_dir)
    if checkpoint_dir is not None and checkpoint_dir != Path("artifacts/checkpoint"):
        return MatGraphVerifier.from_checkpoint(checkpoint_dir)
    return MatGraphVerifier()


def main(argv: list[str] | None = None) -> int:
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        load_dotenv()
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
    p_paper.add_argument("--reuse-checkpoints", action="store_true")
    p_paper.add_argument("--crabnet-epochs", type=int, default=16)

    p_real_collect = sub.add_parser(
        "real-bench-collect",
        help="Extract Pass@1 -> verify -> Pass@2 claims from PDFs or arXiv IDs",
    )
    p_real_collect.add_argument("--sources", nargs="*", default=[])
    p_real_collect.add_argument("--manifest", type=Path, default=None)
    p_real_collect.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoint"))
    p_real_collect.add_argument("--cache-dir", type=Path, default=Path("data/raw/pdfs"))
    p_real_collect.add_argument(
        "--output-jsonl", type=Path, default=Path("reports/matphysbench_real_claims.jsonl")
    )
    p_real_collect.add_argument(
        "--output-csv", type=Path, default=Path("reports/matphysbench_real_annotations.csv")
    )
    p_real_collect.add_argument("--provider", type=str, default=None)
    p_real_collect.add_argument("--model", type=str, default=None)
    p_real_collect.add_argument("--base-url", type=str, default=None)
    p_real_collect.add_argument("--max-records-per-paper", type=int, default=20)
    p_real_collect.add_argument("--max-pages", type=int, default=12)
    p_real_collect.add_argument("--skip-errors", action="store_true")

    p_real_merge = sub.add_parser(
        "real-bench-merge",
        help="Sync human CSV annotations back into MatPhysBench-Real JSONL",
    )
    p_real_merge.add_argument("--claims-jsonl", type=Path, required=True)
    p_real_merge.add_argument("--annotated-csv", type=Path, required=True)
    p_real_merge.add_argument("--output-jsonl", type=Path, default=None)

    p_real_eval = sub.add_parser(
        "real-bench-eval",
        help="Score annotated MatPhysBench-Real claims (Pass@1 vs Pass@2 & verifier F1)",
    )
    p_real_eval.add_argument("--claims-jsonl", type=Path, required=True)
    p_real_eval.add_argument(
        "--output-json", type=Path, default=Path("reports/matphysbench_real_results.json")
    )

    p_judge = sub.add_parser(
        "llm-judge-eval",
        help="Evaluate LLM-as-judge baseline against MatGraphVerify",
    )
    p_judge.add_argument("--input", type=Path, default=Path("reports/matphysbench_v1.jsonl"))
    p_judge.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoint"))
    p_judge.add_argument("--output-json", type=Path, default=Path("reports/llm_judge_results.json"))
    p_judge.add_argument("--provider", type=str, default=None)
    p_judge.add_argument("--model", type=str, default=None)
    p_judge.add_argument("--base-url", type=str, default=None)
    p_judge.add_argument("--include-source-span", action="store_true")
    p_judge.add_argument("--max-cases", type=int, default=None)
    p_judge.add_argument("--max-workers", type=int, default=4)
    p_judge.add_argument("--input-cost-per-1m", type=float, default=None)
    p_judge.add_argument("--output-cost-per-1m", type=float, default=None)

    p_multi = sub.add_parser(
        "llm-judge-multi",
        help="Benchmark multiple LLM judges head-to-head against MatGraphVerify",
    )
    p_multi.add_argument(
        "--input", type=Path, default=Path("reports/matphysbench_real_claims.jsonl")
    )
    p_multi.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoint"))
    p_multi.add_argument(
        "--output-json", type=Path, default=Path("reports/llm_judge_multi_results.json")
    )
    p_multi.add_argument("--per-model-dir", type=Path, default=Path("reports/llm_judge_multi"))
    p_multi.add_argument("--dataset-label", type=str, default=None)
    p_multi.add_argument("--provider", type=str, default=None)
    p_multi.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_MULTI_JUDGE_MODELS),
        help="Comma-separated list of model identifiers.",
    )
    p_multi.add_argument("--base-url", type=str, default=None)
    p_multi.add_argument("--include-source-span", action="store_true")
    p_multi.add_argument("--max-cases", type=int, default=None)
    p_multi.add_argument("--max-workers", type=int, default=4)
    p_multi.add_argument("--timeout", type=float, default=60.0)
    p_multi.add_argument("--reuse-existing", action="store_true")

    p_env = sub.add_parser(
        "env-eval",
        help="Run multi-turn verifiable agent eval and Socratic trajectory export",
    )
    p_env.add_argument(
        "--source",
        choices=["controlled", "real", "jsonl"],
        default="controlled",
    )
    p_env.add_argument(
        "--input",
        type=Path,
        default=Path("reports/matphysbench_real_claims.jsonl"),
    )
    p_env.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p_env.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoint"))
    p_env.add_argument("--max-turns", type=int, default=3)
    p_env.add_argument(
        "--hint-mode",
        choices=["progressive", "full"],
        default="progressive",
    )
    p_env.add_argument("--max-cases", type=int, default=None)
    p_env.add_argument("--n-clean", type=int, default=80)
    p_env.add_argument("--n-noisy", type=int, default=160)
    p_env.add_argument("--seed", type=int, default=42)
    p_env.add_argument("--provider", type=str, default=None)
    p_env.add_argument("--model", type=str, default=None)
    p_env.add_argument("--base-url", type=str, default=None)
    p_env.add_argument("--output-json", type=Path, default=None)
    p_env.add_argument("--export-socratic-jsonl", type=Path, default=None)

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
            reuse_checkpoints=args.reuse_checkpoints,
            crabnet_epochs=args.crabnet_epochs,
        )
        summary = {k: res[k] for k in ("seeds", "multi_seed_summary", "closed_loop")}
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "real-bench-collect":
        sources: list[str | Path] = list(args.sources)
        if args.manifest is not None:
            for ln in args.manifest.read_text(encoding="utf-8").splitlines():
                stripped = ln.strip()
                if stripped and not stripped.startswith("#"):
                    sources.append(stripped)
        if not sources:
            parser.error("Provide at least one --sources item or --manifest file.")
        verifier = _load_verifier(args.checkpoint_dir)
        llm_cfg = {
            k: v
            for k, v in {
                "provider": args.provider,
                "model": args.model,
                "base_url": args.base_url,
            }.items()
            if v is not None
        }
        claims = collect_real_bench_claims(
            sources,
            verifier,
            cache_dir=args.cache_dir,
            max_records_per_paper=args.max_records_per_paper,
            max_pages=args.max_pages,
            llm_config=llm_cfg or None,
            skip_errors=args.skip_errors,
        )
        save_real_claims(claims, args.output_jsonl, csv_path=args.output_csv)
        print(
            json.dumps(
                {
                    "n_papers": len({c.paper_id for c in claims}),
                    "n_claims": len(claims),
                    "n_flagged_pass1": sum(
                        1 for c in claims if not c.pass1_verification.is_plausible
                    ),
                    "output_jsonl": str(args.output_jsonl),
                    "output_csv": str(args.output_csv),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "real-bench-merge":
        updated = merge_annotations_csv(
            claims_jsonl=args.claims_jsonl,
            annotated_csv=args.annotated_csv,
            output_jsonl=args.output_jsonl,
        )
        n_ann = sum(1 for c in updated if c.truth_is_valid_claim is not None)
        print(json.dumps({"n_total": len(updated), "n_annotated": n_ann}, indent=2))
        return 0

    if args.command == "real-bench-eval":
        claims = load_real_claims(args.claims_jsonl)
        report = evaluate_real_bench(claims)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "llm-judge-eval":
        cases, _ = _load_judge_cases(args.input, parser, args.max_cases)
        extractor = OpenAICompatibleExtractor(
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
        )
        verifier = _load_verifier(args.checkpoint_dir)
        report = evaluate_llm_judge(
            cases,
            extractor,
            include_source_span=args.include_source_span,
            max_workers=args.max_workers,
            verifier_for_comparison=verifier,
            input_cost_per_1m=args.input_cost_per_1m,
            output_cost_per_1m=args.output_cost_per_1m,
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary = {k: v for k, v in report.items() if k != "records"}
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "llm-judge-multi":
        cases, default_label = _load_judge_cases(args.input, parser, args.max_cases)
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        if not models:
            parser.error("--models must contain at least one model name.")
        verifier = _load_verifier(args.checkpoint_dir)
        report = evaluate_multi_llm_judges(
            cases,
            extractor_factory=lambda model_name: OpenAICompatibleExtractor(
                provider=args.provider,
                model=model_name,
                base_url=args.base_url,
                timeout=args.timeout,
                max_retries=4,
                retry_timeouts=True,
            ),
            models=models,
            include_source_span=args.include_source_span,
            max_workers=args.max_workers,
            verifier_for_comparison=verifier,
            per_model_dir=args.per_model_dir,
            dataset_label=args.dataset_label or default_label,
            reuse_existing=args.reuse_existing,
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "env-eval":
        verifier = _load_verifier(args.checkpoint_dir)
        snippets_by_id = {}
        tasks: list[EnvTask] = []
        if args.source == "controlled":
            samples = load_jarvis_dft_3d(args.raw_dir, seed=args.seed)
            exp_samples = load_foundry_exp_bandgaps(args.raw_dir)
            train_s, cal_f, test_samples = split_by_reduced_formula(samples, seed=args.seed)
            cal_formulas = {s.reduced_formula for s in cal_f}
            train_formulas = {s.reduced_formula for s in train_s}
            test_exp = [
                e
                for e in exp_samples
                if e.reduced_formula not in train_formulas and e.reduced_formula not in cal_formulas
            ]
            snippets = build_literature_snippets(
                test_samples,
                test_exp,
                n_clean=args.n_clean,
                n_noisy=args.n_noisy,
                seed=args.seed,
            )
            if args.max_cases is not None:
                snippets = snippets[: args.max_cases]
            for snip in snippets:
                snippets_by_id[snip.snippet_id] = snip
                tasks.append(EnvTask.from_snippet(snip))
        elif args.source == "real":
            claims = [c for c in load_real_claims(args.input) if c.truth_is_valid_claim is not None]
            if args.max_cases is not None:
                claims = claims[: args.max_cases]
            tasks = [EnvTask.from_real_claim(c) for c in claims]
        else:
            raw_lines = args.input.read_text(encoding="utf-8").splitlines()
            tasks = [EnvTask.model_validate_json(ln) for ln in raw_lines if ln.strip()]
            if args.max_cases is not None:
                tasks = tasks[: args.max_cases]

        if not tasks:
            parser.error("No evaluation tasks found for env-eval.")

        if args.provider or args.model or args.base_url:
            extractor = OpenAICompatibleExtractor(
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
            )

            def policy_factory():
                return LLMSocraticPolicy(extractor)

        else:

            def policy_factory():
                return HeuristicSocraticPolicy()

        report = evaluate_agent_env(
            tasks,
            verifier,
            policy_factory=policy_factory,
            snippets_by_id=snippets_by_id,
            max_turns=args.max_turns,
            hint_mode=args.hint_mode,
            export_socratic_jsonl=args.export_socratic_jsonl,
        )
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary = {k: v for k, v in report.items() if k != "episodes"}
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
