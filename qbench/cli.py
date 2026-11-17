"""Command line: ``python -m qbench {offline,serve,sweep,report} ...``."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import config as cfg
from . import report

CACHE = Path(".cache")


def _offline(args: argparse.Namespace) -> int:
    from . import offline

    conf = cfg.load(args.config)
    result = offline.run(conf, conf.variant(args.variant), CACHE)
    path = offline.write(result, args.out)
    print(f"wrote {path}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    from . import serve

    conf = cfg.load(args.config)
    names = args.variants or [v.name for v in conf.variants]
    variants = []
    for name in names:
        variants.append(serve.run(conf, conf.variant(name), CACHE, args.out / "logs" / f"serve-{name}.log"))
        print(f"served {name}")
    payload = {
        "settings": {"requests": conf.serve_requests, "output_tokens": conf.output_tokens},
        "variants": variants,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "serve.json").write_text(json.dumps(payload, indent=2))
    return 0


def _sweep(args: argparse.Namespace) -> int:
    """Run ``offline`` for every variant, each in a fresh process, then write the report."""
    conf = cfg.load(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "logs").mkdir(exist_ok=True)
    failed = []
    for v in conf.variants:
        if args.skip_existing and (args.out / f"{v.name}.json").exists():
            print(f"skip {v.name} (result exists)")
            continue
        print(f"== {v.name}", flush=True)
        with (args.out / "logs" / f"offline-{v.name}.log").open("wb") as log:
            code = subprocess.call(
                [sys.executable, "-m", "qbench", "offline", "--config", str(args.config), "--variant", v.name, "--out", str(args.out)],
                stdout=log, stderr=subprocess.STDOUT,
            )
        if code != 0:
            failed.append(v.name)
            print(f"   failed (exit {code}); see logs/offline-{v.name}.log")
    _write_report(args.out)
    if failed:
        print(f"failed variants: {failed}")
        return 1
    return 0


def _write_report(out: Path) -> None:
    results = report.load_results(out)
    serve_path = out / "serve.json"
    serve = json.loads(serve_path.read_text()) if serve_path.exists() else None
    (out / "REPORT.md").write_text(report.markdown(results, serve))
    (out / "throughput.svg").write_text(report.svg_chart(results))
    print(f"wrote {out / 'REPORT.md'} and {out / 'throughput.svg'}")


def _report(args: argparse.Namespace) -> int:
    _write_report(args.out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qbench", description="vLLM quantization benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("offline", help="throughput sweep + GSM8K for one variant")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.set_defaults(func=_offline)

    p = sub.add_parser("serve", help="load-test variants behind `vllm serve`")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--variants", nargs="*")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.set_defaults(func=_serve)

    p = sub.add_parser("sweep", help="offline benchmark for every variant, then the report")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--skip-existing", action="store_true")
    p.set_defaults(func=_sweep)

    p = sub.add_parser("report", help="rebuild REPORT.md and the chart from result files")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.set_defaults(func=_report)

    args = parser.parse_args(argv)
    return args.func(args)
