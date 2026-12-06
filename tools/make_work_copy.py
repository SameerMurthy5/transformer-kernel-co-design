"""Copy the experiment tree to a new directory for disposable reproduction runs."""

import argparse
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("mode", choices=("archive", "synthetic", "trace", "profiling"))
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    root = args.destination.resolve()
    if root.is_relative_to(source):
        parser.error("destination must be outside the submission checkout")
    root.mkdir(parents=True, exist_ok=False)
    experiment = Path("experiments/adaptive_selection")

    def ignored(directory, names):
        relative = Path(directory).relative_to(source / experiment)
        omit = set(shutil.ignore_patterns("__pycache__", "*.pyc", ".archived_evidence")(directory, names))
        if args.mode == "synthetic" and relative == Path("results"):
            omit.update(names)
        if args.mode == "trace" and relative == Path("workload_characterization"):
            omit.update(name for name in names if name in {"invocations.jsonl", "runs.json"}
                        or (name.startswith("observed_") and name.endswith(".jsonl")))
        if args.mode == "profiling" and relative == Path("results"):
            omit.add("profiling")
        return omit

    shutil.copy2(source / "LIGER_BASE_COMMIT", root)
    shutil.copytree(source / experiment, root / experiment, ignore=ignored)
    if (source / ".git").exists():
        revision = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "--verify", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        if revision.returncode == 0:
            (root / "SUBMISSION_REVISION").write_text(revision.stdout)
    if args.mode == "synthetic":
        (root / experiment / "results").mkdir(exist_ok=True)
    print(root / experiment)


if __name__ == "__main__":
    main()
