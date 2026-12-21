# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["kfp==2.16.1", "kfp-kubernetes==2.16.1", "pydantic>=2,<3", "python-dotenv>=1,<2", "httpx>=0.28,<1"]
# ///
"""Build the launcher, compile the pipeline, or submit a local export and collect its results."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, mkdtemp
from uuid import uuid4
from zipfile import ZipFile

from dotenv import dotenv_values
from kfp import Client, compiler

from pipeline import optimizer_pipeline

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from auto_analyzer.artifacts import load_bundle
from auto_analyzer import agent_trials, source_kit
from auto_analyzer.tuning import COMPLETENESS_TRIAL, read_kit, select_winner


def pack(root, validation, destination, trial=None):
    bundle = load_bundle(root)
    _, winner = select_winner(bundle)
    kit, config = read_kit(bundle, winner)
    if config["vector_store"]["provider_type"] != "milvus":
        raise ValueError("This cluster component currently supports Milvus-backed patterns")
    paths = {bundle.root / a.path for a in bundle.artifacts.values()} | {kit}
    for candidate in bundle.candidates:
        pattern_path = bundle.root / bundle.artifacts[candidate.pattern_ref.artifact_id].path
        trace = pattern_path.with_name("conversations.json")
        if trace.is_file():
            paths.add(trace)
    if trial in (None, source_kit.TRIAL, agent_trials.REBUILD):
        paths.update(path for _, path in source_kit.extraction_files(bundle))
    with tarfile.open(destination, "w:gz", dereference=True) as archive:
        for path in sorted(paths):
            if not path.resolve().is_relative_to(bundle.root) or path.is_symlink():
                raise ValueError("An export file links outside the staged files")
            archive.add(path, arcname="run/" + path.relative_to(bundle.root).as_posix(), recursive=False)
        if validation:
            if not Path(validation).is_file():
                raise ValueError("Validation benchmark file is missing")
            archive.add(Path(validation).resolve(), arcname="validation.json", recursive=False)


def build(oc, base_image=None):
    name = "auto-analyzer-optimizer"
    with TemporaryDirectory() as temp:
        context = Path(temp)
        for pattern in ("auto_analyzer/*.py", "components/optimizer/launcher.py", "components/optimizer/worker.py",
                        "components/optimizer/kfp_artifacts.py"):
            for path in REPO.glob(pattern):
                target = context / path.relative_to(REPO)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        shutil.copyfile(REPO / "components/optimizer/Containerfile", context / "Dockerfile")
        if not oc("get", "bc", name, "--ignore-not-found", "-o", "name", capture_output=True).stdout.strip():
            oc("new-build", "--binary", "--strategy=docker", "--name", name)
        build_args = [f"--build-arg=BASE_IMAGE={base_image}"] if base_image else []
        oc("start-build", name, "--from-dir", temp, "--follow", "--wait", *build_args)


@contextmanager
def transfer(oc, claim, image):
    # Close the writer before KFP schedules against the ReadWriteOnce claim.
    pod = "aa-transfer-" + uuid4().hex[:12]
    spec = {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": pod}, "spec": {
        "automountServiceAccountToken": False, "restartPolicy": "Never", "activeDeadlineSeconds": 900,
        "securityContext": {"runAsNonRoot": True, "seccompProfile": {"type": "RuntimeDefault"}},
        "containers": [{"name": "transfer", "image": image, "command": ["sleep", "900"],
                        "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
                        "volumeMounts": [{"name": "data", "mountPath": "/transfer"}]}],
        "volumes": [{"name": "data", "persistentVolumeClaim": {"claimName": claim}}]}}
    oc("create", "-f", "-", input=json.dumps(spec).encode())
    try:
        oc("wait", "--for=condition=Ready", "pod/" + pod, "--timeout=300s")
        yield pod
    finally:
        oc("delete", "pod", pod, "--ignore-not-found", "--timeout=120s")


def collect(oc, claim, image, output):
    with transfer(oc, claim, image) as pod:
        with TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "results.zip"
            with zip_path.open("wb") as out:
                oc("exec", pod, "--", "cat", "/transfer/results.zip", stdout=out)
            with ZipFile(zip_path) as archive:
                if not archive.namelist() or archive.testzip():
                    raise ValueError("Result archive is empty or corrupt")
                output.mkdir(parents=True, exist_ok=True)
                folder = Path(mkdtemp(prefix="cluster-", dir=output.resolve()))
                archive.extractall(folder)
    print(f"Results: {folder}", flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "compile", "run", "collect"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--claim", help="Retained optimizer PVC for collect")
    parser.add_argument("--trial", choices=[COMPLETENESS_TRIAL, source_kit.TRIAL, *agent_trials.TOOLS],
                        help="Run one controlled trial in the sandbox")
    args = parser.parse_args()
    if args.trial and args.action != "run":
        parser.error("--trial applies to run")
    env = {**dotenv_values(args.env_file, interpolate=False), **os.environ}
    if args.action == "compile":
        compiler.Compiler().compile(optimizer_pipeline, str(args.output or "optimizer.yaml"))
        return
    project, context = env.get("CLUSTER_PROJECT"), env.get("CLUSTER_CONTEXT")
    if not project or not context:
        parser.error("Set CLUSTER_PROJECT and CLUSTER_CONTEXT in .env")
    def oc(*args, **kwargs):
        return subprocess.run(["oc", "--context", context, "-n", project, *args], check=True, **kwargs)
    if args.action == "build":
        build(oc, env.get("ANALYZER_KFP_BASE_IMAGE"))
        return
    image = env.get("ANALYZER_LAUNCHER_IMAGE") or (
        f"image-registry.openshift-image-registry.svc:5000/{project}/auto-analyzer-optimizer:latest")
    output = Path(args.output or env.get("ANALYZER_OUTPUT") or "reports").expanduser()
    if args.action == "collect":
        if not args.claim:
            parser.error("Supply the claim printed by the run command")
        collect(oc, args.claim, image, output)
        return
    root = args.artifacts or env.get("ANALYZER_ARTIFACTS")
    if not root or not env.get("ANALYZER_SANDBOX_IMAGE"):
        parser.error("Set ANALYZER_ARTIFACTS and ANALYZER_SANDBOX_IMAGE")
    gateway_secret = env.get("OPENSHELL_GATEWAY_SECRET") or "optimizer-gateway-client"
    maas_secret = env.get("ANALYZER_MAAS_SECRET") or "maas"
    milvus_secret = env.get("ANALYZER_MILVUS_SECRET") or "milvus"
    claim = "aa-optimizer-" + uuid4().hex[:12]
    with TemporaryDirectory() as tmp:
        package = Path(tmp) / "optimizer.yaml"
        inputs = Path(tmp) / "inputs.tar.gz"
        pack(Path(root).expanduser(), env.get("ANALYZER_VALIDATION_BENCHMARK"), inputs, args.trial)
        compiler.Compiler().compile(optimizer_pipeline, str(package))
        oc("get", "secret", gateway_secret, maas_secret, milvus_secret, "-o", "name")
        gateway = env.get("OPENSHELL_GATEWAY") or "https://" + oc(
            "get", "route", "openshell-gateway", "-n", "openshell", "-o",
            "jsonpath={.spec.host}", capture_output=True).stdout.decode()
        host = env.get("KFP_ENDPOINT") or "https://" + oc(
            "get", "route", "ds-pipeline-dspa", "-o", "jsonpath={.spec.host}", capture_output=True).stdout.decode()
        token = oc("whoami", "-t", capture_output=True).stdout.decode().strip()
        client = Client(host=host, namespace=project, existing_token=token, ssl_ca_cert=env.get("SSL_CERT_FILE") or None)
        manifest = {"apiVersion": "v1", "kind": "PersistentVolumeClaim", "metadata": {"name": claim},
                    "spec": {"accessModes": ["ReadWriteOnce"], "resources": {"requests": {"storage": "1Gi"}}}}
        print(f"Staging claim: {claim}", flush=True)
        oc("create", "-f", "-", input=json.dumps(manifest).encode())
        try:
            with transfer(oc, claim, image) as pod, inputs.open("rb") as stream:
                oc("exec", "-i", pod, "--", "sh", "-c", "cat > /transfer/inputs.tar.gz", stdin=stream)
        except BaseException:
            oc("delete", "pvc", claim, "--wait=false")
            raise
        run = client.create_run_from_pipeline_package(
            str(package), arguments=dict(claim=claim, launcher_image=image, sandbox_image=env["ANALYZER_SANDBOX_IMAGE"],
                                         gateway=gateway, gateway_secret=gateway_secret,
                                         workspace=env.get("OPENSHELL_WORKSPACE") or "default",
                                         maas_secret=maas_secret, milvus_secret=milvus_secret,
                                         trial=args.trial or "autonomous"),
            experiment_name="auto-analyzer", run_name=claim, namespace=project, enable_caching=False)
        print(f"KFP run: {run.run_id}", flush=True)
        result = run.wait_for_run_completion(timeout=12 * 60 * 60)
        if result.state.lower() != "succeeded":
            sys.exit(f"KFP run {result.state}. Claim {claim} retained. Use collect --claim {claim} for a partial report.")
        collect(oc, claim, image, output)
        oc("delete", "pvc", claim, "--wait=false")


if __name__ == "__main__":
    main()
