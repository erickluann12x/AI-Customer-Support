import argparse
import asyncio
from pathlib import Path

from pydantic import ValidationError

from app.config import Settings
from evals.dataset import DEFAULT_DATASET, load_dataset
from evals.runner import report_json, run_local, run_simulated, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic support behavioral evaluations.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, help="New JSON report file. Defaults to stdout.")
    parser.add_argument("--local", action="store_true", help="Explicitly enable local Ollama inference.")
    parser.add_argument("--model", help="Use an already installed model with --local.")
    args = parser.parse_args()
    if args.model is not None and not args.local:
        parser.error("--model requires --local")
    try:
        dataset = load_dataset(args.dataset)
        if args.local:
            settings = Settings(ollama_model=args.model) if args.model is not None else Settings()
            report = asyncio.run(run_local(dataset, settings=settings, allow_local_inference=True))
        else:
            report = asyncio.run(run_simulated(dataset))
        if args.output is None:
            print(report_json(report), end="")
        else:
            write_report(report, args.output)
    except ValidationError as exc:
        parser.error(str(exc.errors(include_input=False, include_context=False, include_url=False)))
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
