"""Guards and environment checks for the standalone experiment checkout."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent


def require_work_copy(output=None):
    def protected(directory):
        return (directory / ".archived_evidence").is_file()

    candidate = Path(output).resolve() if output is not None else HERE
    if protected(HERE) or any(protected(directory) for directory in (candidate, *candidate.parents)):
        raise SystemExit("Archived evidence is protected. Create a work copy using tools/make_work_copy.py.")


def select_rtx3090():
    """Select an ordinal in the process's current CUDA visibility order."""
    import torch

    ordinal = int(os.environ.get("PROFILE_GPU_ORDINAL", "0"))
    if not 0 <= ordinal < torch.cuda.device_count():
        raise RuntimeError(f"CUDA ordinal {ordinal} is unavailable")
    gpu = torch.cuda.get_device_properties(ordinal)
    if not gpu.name.endswith("RTX 3090") or (gpu.major, gpu.minor, gpu.multi_processor_count) != (8, 6, 82):
        raise RuntimeError(f"Expected RTX 3090 at CUDA ordinal {ordinal}, found {gpu.name}")
    torch.cuda.set_device(ordinal)
    return gpu


def git_output(directory, *args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(directory), *args], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def liger_provenance():
    import liger_kernel

    module = Path(liger_kernel.__file__).resolve()
    distribution = importlib.metadata.distribution("liger-kernel")
    direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    url = urlsplit(direct_url.get("url", ""))
    checkout = Path(unquote(url.path)).resolve() if url.scheme == "file" else None
    revision = None
    status = "unverified"
    if checkout and direct_url.get("dir_info", {}).get("editable"):
        root = git_output(checkout, "rev-parse", "--show-toplevel")
        if root and checkout == Path(root).resolve() and module.is_relative_to(checkout):
            relative = module.relative_to(checkout).as_posix()
            if git_output(checkout, "ls-files", "--error-unmatch", "--", relative) == relative:
                revision = git_output(checkout, "rev-parse", "HEAD")
                dirty = git_output(checkout, "status", "--porcelain", "--untracked-files=no")
                status = {None: "unverified", "": "clean editable checkout"}.get(dirty, "dirty editable checkout")
    elif any(Path(distribution.locate_file(f)).resolve() == module for f in distribution.files or []):
        revision = direct_url.get("vcs_info", {}).get("commit_id")
        if revision:
            status = "installed VCS distribution metadata"
    submission = HERE.parents[1]
    copied_revision = submission / "SUBMISSION_REVISION"
    revision_of_experiment = None
    if (submission / ".git").exists():
        revision_of_experiment = git_output(submission, "rev-parse", "HEAD")
    elif copied_revision.is_file():
        revision_of_experiment = copied_revision.read_text().strip()
    return {
        "liger_commit": revision,
        "liger_provenance_status": status,
        "liger_module": str(module),
        "experiment_commit": revision_of_experiment,
    }


def check_liger():
    metadata = liger_provenance()
    print(json.dumps(metadata, indent=2), flush=True)
    pin = (HERE.parents[1] / "LIGER_BASE_COMMIT").read_text().strip()
    if metadata["liger_commit"] != pin or metadata["liger_provenance_status"] in {
        "unverified", "dirty editable checkout"
    }:
        raise SystemExit(f"Expected imported Liger from clean pinned revision {pin}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("gpu", "liger", "output"))
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    if args.check == "gpu":
        gpu = select_rtx3090()
        print(f"{gpu.name}, SM {gpu.major}.{gpu.minor}, {gpu.multi_processor_count} SMs")
    elif args.check == "liger":
        check_liger()
    else:
        require_work_copy(args.output)


if __name__ == "__main__":
    main()
