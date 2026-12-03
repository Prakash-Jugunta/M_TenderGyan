import argparse

from src.benchmark_pipeline import run_evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate cached candidate outputs with NVIDIA Nemotron.")
    parser.add_argument("--limit", type=int, default=1, help="maximum number of saved PDFs to evaluate")
    parser.add_argument("--experiment", help="experiment folder name; defaults to a model/prompt fingerprint")
    args = parser.parse_args(argv)
    run_evaluation(args.limit, args.experiment)


if __name__ == "__main__":
    main()
