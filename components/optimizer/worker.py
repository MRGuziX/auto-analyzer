"""Runs inside the sandbox using the starter kit's Python runtime."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from zipfile import ZipFile

ROOT = Path("/sandbox/optimizer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", nargs="?", default="autonomous")
    trial = parser.parse_args().trial
    mode = ["--autonomous"] if trial == "autonomous" else ["--trial", trial]
    # Only the launcher writes these inputs. Keep the service credentials in memory.
    connections = json.load(sys.stdin)
    env = dict(os.environ, **connections)
    python = "/usr/bin/python3.12"
    env.update(ANALYZER_RUNTIME_PYTHON=python, ANALYZER_SANDBOX_RUNTIME="1", OPENSHELL_GRPC_PROXY_PORT="18080",
               PYTHONPATH=f"{ROOT}/code:/sandbox/.local/lib/python3.12/site-packages:"
                          "/sandbox/.local/lib64/python3.12/site-packages",
               UNITXT_USE_ONLY_LOCAL_CATALOGS="True", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if Path("/sandbox/uv.lock").is_file():
        env["ANALYZER_RUNTIME_LOCK"] = "/sandbox/uv.lock"
    with ZipFile(ROOT / "code.zip") as code:
        code.extractall(ROOT / "code")
    with tarfile.open(ROOT / "inputs.tar.gz", "r:gz") as inputs:
        if any(not item.isfile() for item in inputs.getmembers()):
            raise ValueError("Expected regular files in the input archive")
        inputs.extractall(ROOT / "input", filter="data")
    if (ROOT / "input/validation.json").is_file():
        env["ANALYZER_VALIDATION_BENCHMARK"] = str(ROOT / "input/validation.json")
    results = ROOT / "results"
    results.mkdir()
    try:
        # The kit's local gRPC proxy outlives the evaluation and inherits stderr.
        # A regular file lets the exec stream close as soon as the worker exits.
        with (ROOT / "runtime.log").open("wb") as log:
            return subprocess.run(
                [python, "/sandbox/proxychains_entrypoint.py", python, "-P", "-m", "auto_analyzer",
                 "tune", *mode, "--artifacts", str(ROOT / "input/run"), "--output", str(results)],
                cwd=ROOT, env=env, stderr=log,
            ).returncode
    finally:
        shutil.make_archive(str(ROOT / "results"), "zip", results)


if __name__ == "__main__":
    sys.exit(main())
