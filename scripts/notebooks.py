"""Execute both notebooks with the local Python kernel, keeping source notebooks clean."""

import argparse
import logging
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["smoke", "full"], default="full", nargs="?")
    profile = parser.parse_args().profile
    logging.basicConfig(level=logging.INFO)
    root = Path(__file__).resolve().parents[1]
    run = root / "runs" / profile
    if not (run / "results.csv").is_file():
        raise FileNotFoundError("Run the corresponding pipeline before executing both notebooks.")
    os.environ.update(NEWS_PROFILE=profile, NEWSBENCH_RUN=str(run))
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    for name in ("eda", "results"):
        path = root / "notebooks" / f"{name}.ipynb"
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(notebook, timeout=300, kernel_name="python3")
        client.execute(cwd=str(root))
        nbformat.write(notebook, run / path.name)
        logging.info("Executed %s", run / path.name)


if __name__ == "__main__":
    main()
