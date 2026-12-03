import argparse
from pathlib import Path

from src.benchmark_pipeline import PDF_DIR, run_evaluation, run_generation


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate cached candidates, then evaluate them with NVIDIA Nemotron."
    )
    parser.add_argument("--batch", type=Path, default=PDF_DIR, help="folder containing PDF tenders")
    parser.add_argument("--limit", type=int, default=1, help="maximum number of PDFs to process")
    parser.add_argument("--experiment", help="experiment folder name; defaults to a model/prompt fingerprint")
    args = parser.parse_args(argv)
    run_generation(args.batch, args.limit, args.experiment)
    run_evaluation(args.limit, args.experiment)


if __name__ == "__main__":
    main()
