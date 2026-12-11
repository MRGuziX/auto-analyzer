import json
from pathlib import Path
from subprocess import CompletedProcess, run
import sys
from zipfile import ZipFile

import pytest

from components.optimizer.launcher import RECEIVE_FILE, SEND_FILE, optimize


@pytest.mark.parametrize("worker_exit", [0, 1])
def test_sandbox_transport_and_cleanup(tmp_path, worker_exit):
    source = tmp_path / "source"
    (source / "auto_analyzer").mkdir(parents=True)
    (source / "auto_analyzer/tune.py").touch()
    (source / "worker.py").touch()
    files = tmp_path / "data"
    files.mkdir()
    (files / "inputs.tar.gz").touch()
    values = {"MAAS_BASE_URL": "https://models.test/v1", "MAAS_API_KEY": "private-key",
              "MILVUS_URI": "https://index.test:19530"}
    trial = "autonomous" if worker_exit else "answer-completeness"
    calls = []
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    (files / "inputs.tar.gz").write_bytes(bytes(range(256)) * 513)

    def cli(*args, **kwargs):
        calls.append(args)
        if args[:2] == ("policy", "get"):
            return CompletedProcess(args, 0, stdout=b'{"policy":{"network_policies":{"old":{}}}}')
        if args[:2] == ("policy", "set"):
            policy = json.loads(Path(args[4]).read_text())
            assert set(policy["network_policies"]) == {"maas", "milvus"}
            assert policy["network_policies"]["milvus"]["endpoints"][0]["port"] == 19530
        if "input" in kwargs:
            assert args[-1] == trial
            assert json.loads(kwargs["input"]) == values
            return CompletedProcess(args, worker_exit)
        if RECEIVE_FILE in args:
            dest = sandbox / Path(args[-2]).name
            return run([sys.executable, "-c", RECEIVE_FILE, str(dest), args[-1]], **kwargs)
        if SEND_FILE in args:
            with ZipFile(sandbox / "results.zip", "w") as z:
                z.writestr("tune/report.json", json.dumps({"selected": "original", "kit": "starter_kit.zip",
                                                         "plan": {"pattern": "Best"}}))
                for item in ("leaderboard.json", "leaderboard.html", "starter_kit.zip"):
                    z.writestr("tune/" + item, "")
            return run([sys.executable, "-c", SEND_FILE, str(sandbox / "results.zip")], **kwargs)
        return CompletedProcess(args, 0)

    args = (cli, "optimizer-unique", "runtime", values, files, tmp_path, source)
    if worker_exit:
        with pytest.raises(RuntimeError, match="Optimizer failed"):
            optimize(*args, trial=trial)
    else:
        assert optimize(*args, trial=trial) == "Best"
    assert calls[-1] == ("sandbox", "delete", "optimizer-unique")
    assert all("private-key" not in str(args) for args in calls)
    assert (files / "results.zip").is_file()
    assert (sandbox / "inputs.tar.gz").read_bytes() == (files / "inputs.tar.gz").read_bytes()
