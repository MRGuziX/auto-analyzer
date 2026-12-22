"""Run one optimizer in OpenShell and collect its results on a per-run PVC."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
from urllib.parse import urlsplit
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

PYTHON = "/usr/bin/python3.12"
REMOTE = "/sandbox/optimizer"
SOURCE = Path(__file__).resolve().parent
TRANSFER = Path("/transfer")

# The cluster supervisor supports exec streams, including versions that
# predate the CLI's separate file-transfer protocol. Use ASCII on the wire.
RECEIVE_FILE = """
import base64, hashlib, sys
with open(sys.argv[1], 'wb') as dest:
    base64.decode(sys.stdin.buffer, dest)
with open(sys.argv[1], 'rb') as dest:
    if hashlib.file_digest(dest, 'sha256').hexdigest() != sys.argv[2]:
        sys.exit('Input file checksum mismatch')
"""
SEND_FILE = """
import base64, sys
with open(sys.argv[1], 'rb') as source:
    base64.encode(source, sys.stdout.buffer)
"""


def connections(maas, milvus):
    required = ("MAAS_BASE_URL", "MAAS_API_KEY", "MILVUS_URI")
    values = {}
    for directory, keys in [(maas, required[:2]), (milvus, (*required[2:], "MILVUS_TOKEN", "MILVUS_CA_CERT"))]:
        for key in keys:
            file = directory / key
            if file.is_file():
                values[key] = file.read_text().strip()
    return normalize_connections(values)


def normalize_connections(values):
    if any(not values.get(key) for key in ("MAAS_BASE_URL", "MAAS_API_KEY", "MILVUS_URI")):
        raise ValueError("Connection Secrets must supply MAAS_BASE_URL, MAAS_API_KEY and MILVUS_URI")
    cert = values.get("MILVUS_CA_CERT")
    if cert and "-----BEGIN CERTIFICATE-----" not in cert:
        values["MILVUS_CA_CERT"] = base64.b64decode(cert, validate=True).decode()
    return values


def endpoint(uri):
    parsed = urlsplit(uri)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Use HTTP(S) endpoint URLs and separate authentication fields")
    return {"host": parsed.hostname, "port": parsed.port or (443 if parsed.scheme == "https" else 80), "tls": "skip"}


def failure_status(results, values):
    """Read only the optimizer's status, without dumping requests, reports or runtime logs."""
    try:
        with ZipFile(results) as archive:
            reports = [p for p in archive.namelist() if p.endswith("/report.json")]
            if len(reports) != 1:
                return ""
            report = json.loads(archive.read(reports[0]))
    except (OSError, BadZipFile, ValueError):
        return ""
    status = report.get("status") if isinstance(report, dict) else None
    if not isinstance(status, str) or not status.strip():
        return ""
    for key in ("MAAS_API_KEY", "MILVUS_TOKEN", "MILVUS_CA_CERT"):
        if values.get(key):
            status = status.replace(values[key], "[redacted]")
    return " ".join(status.split())[:1500]


def optimize(cli, name, image, values, files, settings, source=SOURCE, trial="autonomous"):
    inputs = [files / "inputs.tar.gz"]
    if trial == "autonomous":
        print("Diagnosing the exported leaderboard with Ragas", flush=True)
        diagnosis = settings / "ragas-report.zip"
        subprocess.run(["/opt/ragas/venv/bin/python", "-E", "-m", "auto_analyzer.ragas_report", inputs[0], diagnosis],
                       cwd=source, env=dict(os.environ, MAAS_BASE_URL=values["MAAS_BASE_URL"],
                                            MAAS_API_KEY=values["MAAS_API_KEY"]), check=True)
        inputs.append(diagnosis)
    # Keep the default filesystem/process restrictions. Replace network grants with the two runtime endpoints.
    policy_path = settings / "policy.json"
    print(f"OpenShell sandbox {name}", flush=True)
    try:
        cli("sandbox", "create", "--name", name, "--from", image, "--no-tty", "--detach",
            "--memory", "8Gi", "--cpu", "2", "--", "sleep", "infinity")
        saved = cli("policy", "get", name, "--full", "-o", "json", capture_output=True).stdout
        policy = json.loads(saved)["policy"]
        policy["network_policies"] = {
            label: {"name": label, "endpoints": [endpoint(values[key])], "binaries": [{"path": PYTHON}]}
            for label, key in [("maas", "MAAS_BASE_URL"), ("milvus", "MILVUS_URI")]
        }
        policy_path.write_text(json.dumps(policy))
        cli("policy", "set", name, "--policy", str(policy_path), "--wait")
        cli("sandbox", "exec", name, "--", "mkdir", "-p", REMOTE)
        code = settings / "code.zip"
        with ZipFile(code, "w") as archive:
            for module in (source / "auto_analyzer").glob("*.py"):
                archive.write(module, "auto_analyzer/" + module.name)
        for path in (source / "worker.py", code, *inputs):
            with path.open("rb") as src, tempfile.TemporaryFile() as encoded:
                digest = hashlib.file_digest(src, "sha256").hexdigest()
                src.seek(0)
                base64.encode(src, encoded)
                encoded.seek(0)
                cli("sandbox", "exec", name, "--no-tty", "--no-login-shell", "--", PYTHON, "-c",
                    RECEIVE_FILE, REMOTE + "/" + path.name, digest, stdin=encoded)
        result = cli("sandbox", "exec", name, "--no-tty", "--", PYTHON, REMOTE + "/worker.py", trial,
                     input=json.dumps(values).encode(), check=False)
        # A failed trial can still return the partial report explaining where it stopped.
        with tempfile.TemporaryDirectory(dir=files) as download:
            dest = Path(download) / "results.zip"
            with tempfile.TemporaryFile() as encoded:
                copied = cli("sandbox", "exec", name, "--no-tty", "--no-login-shell", "--", PYTHON, "-c",
                             SEND_FILE, REMOTE + "/results.zip", stdout=encoded, check=False)
                downloaded = copied.returncode == 0
                if downloaded:
                    encoded.seek(0)
                    with dest.open("wb") as out:
                        base64.decode(encoded, out)
                    with ZipFile(dest) as bundle:
                        if bundle.testzip():
                            raise ValueError("Result archive failed its integrity check")
                    dest.replace(files / "results.zip")
        if result.returncode:
            message = f"Optimizer failed in the sandbox (exit {result.returncode})"
            status = failure_status(files / "results.zip", values) if downloaded else ""
            if status:
                message += f". Last recorded optimizer status: {status}"
            raise RuntimeError(message)
        if not downloaded:
            raise RuntimeError("Could not download the optimizer result archive")
        with ZipFile(files / "results.zip") as archive:
            reports = [p for p in archive.namelist() if p.endswith("/report.json")]
            if len(reports) != 1:
                raise ValueError("Expected one optimizer report")
            report = json.loads(archive.read(reports[0]))
            folder = reports[0].rsplit("/", 1)[0]
            for item in ("leaderboard.json", "leaderboard.html", report["kit"]):
                archive.getinfo(f"{folder}/{item}")
            if trial == "autonomous":
                for item in ("ragas-report.json", "ragas-report.md", "facts.json"):
                    archive.getinfo(f"{folder}/diagnosis/{item}")
            return report["plan"]["pattern"] if report["selected"] == "original" else report["selected"]
    finally:
        cli("sandbox", "delete", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--gateway", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--trial", default="autonomous")
    args = parser.parse_args()
    values = connections(Path("/connections/maas"), Path("/connections/milvus"))
    if not (TRANSFER / "inputs.tar.gz").is_file():
        parser.error("Mount the prepared inputs.tar.gz at /transfer")
    selected = run_gateway(TRANSFER, args.image, args.gateway, args.workspace, values, args.trial)
    args.selected.parent.mkdir(parents=True, exist_ok=True)
    args.selected.write_text(selected)


def run_gateway(files, image, gateway, workspace, values, trial="autonomous"):
    if not image or urlsplit(gateway).scheme != "https":
        raise ValueError("Configure a sandbox image and an HTTPS OpenShell gateway")
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder)
        certs = home / "openshell/gateways/optimizer/mtls"
        certs.mkdir(parents=True)
        for key in ("ca.crt", "tls.crt", "tls.key"):
            shutil.copyfile(Path("/connections/gateway") / key, certs / key)
            (certs / key).chmod(0o600)
        env = dict(os.environ, XDG_CONFIG_HOME=folder, HOME=folder, OPENSHELL_WORKSPACE=workspace)
        subprocess.run(["openshell", "gateway", "add", gateway, "--local", "--name", "optimizer"],
                       check=True, env=env)

        def cli(*args, check=True, **kwargs):
            return subprocess.run(["openshell", "-g", "optimizer", *args], check=check, env=env, **kwargs)

        return optimize(cli, "aa-" + uuid4().hex[:16], image, values, files, home, trial=trial)


if __name__ == "__main__":
    main()
