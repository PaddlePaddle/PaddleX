# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Exercise the scheduled dispatcher without credentials or a live runner."""

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
NIGHTLY = yaml.safe_load((WORKFLOWS / "nightly_gpu.yml").read_text())
JOB = NIGHTLY["jobs"]["dispatch"]
TARGET = "1" * 40
PREVIOUS = "2" * 40


def test_only_schedule_from_upstream_develop():
    # PyYAML interprets unquoted "on" as True.
    assert NIGHTLY[True] == {"schedule": [{"cron": "17 18,21 * * *"}]}
    assert JOB["if"] == (
        "github.repository == 'PaddlePaddle/PaddleX' && github.ref == 'refs/heads/develop'"
    )
    assert JOB["runs-on"] == "ubuntu-24.04"
    assert len(JOB["steps"]) == 1 and "uses" not in JOB["steps"][0]
    target = yaml.safe_load((WORKFLOWS / "gpu_v100_ci.yml").read_text())
    assert "workflow_dispatch" in target[True]


@pytest.fixture
def dispatch(tmp_path, monkeypatch):
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_SHA", TARGET)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = JOB["steps"][0]["run"]
    namespace = {"__name__": "test"}
    exec(compile(code, "nightly_gpu.yml", "exec"), namespace)

    def run(
        *,
        hour=2,
        passed=None,
        recent=False,
        busy=None,
        head=TARGET,
        actual=TARGET,
        fail=False
    ):
        calls = []
        workflow = "repos/PaddlePaddle/PaddleX/actions/workflows/gpu_v100_ci.yml"

        def gh(args):
            assert args[:3] == ["gh", "api", "--method"]
            method, endpoint = args[3], args[6]
            params = dict(field.split("=", 1) for field in args[8::2])
            if method == "POST":
                assert endpoint == workflow + "/dispatches" and params == {
                    "ref": "develop"
                }
                calls.append(endpoint)
                return '{"workflow_run_id": 42}'
            assert method == "GET"
            if endpoint == workflow + "/runs":
                if fail:
                    raise subprocess.CalledProcessError(1, args)
                assert params.pop("per_page") == "1"
                if params.get("status") == "success" or "created" in params:
                    assert params.pop("branch") == "develop"
                    assert params.pop("event") == "workflow_dispatch"
                    if "created" in params:
                        assert params["created"] == ">=2026-12-23T16:00:00Z"
                        found = recent
                    else:
                        found = passed
                else:
                    found = params["status"] == busy
                return json.dumps(
                    {"workflow_runs": [{"id": 1, "head_sha": passed}] if found else []}
                )
            if endpoint.endswith("/git/ref/heads/develop"):
                return json.dumps({"object": {"sha": head}})
            assert endpoint == "repos/PaddlePaddle/PaddleX/actions/runs/42"
            return json.dumps(
                {
                    "event": "workflow_dispatch",
                    "head_branch": "develop",
                    "head_sha": actual,
                }
            )

        monkeypatch.setattr(subprocess, "check_output", gh)
        now = datetime(2026, 12, 24, hour, 17, tzinfo=timezone(timedelta(hours=8)))
        message = namespace["schedule"](now)
        return len(calls), message, summary.read_text() if summary.exists() else ""

    return run


@pytest.mark.parametrize("hour,passed", [(2, None), (5, PREVIOUS)])
def test_dispatch_and_verify_commit(dispatch, hour, passed):
    count, _, summary = dispatch(hour=hour, passed=passed)
    assert count == 1
    assert TARGET in summary and "/actions/runs/42" in summary
    if passed:
        assert passed in summary


@pytest.mark.parametrize(
    "status", ["requested", "waiting", "pending", "queued", "in_progress"]
)
def test_defer_to_active_runs(dispatch, status):
    count, message, _ = dispatch(busy=status)
    assert count == 0 and status in message


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"hour": 6}, "Outside"),
        ({"passed": TARGET}, "already passed"),
        ({"recent": True, "hour": 5}, "Already dispatched"),
        ({"head": PREVIOUS}, "advanced"),
    ],
)
def test_skip_dispatch(dispatch, options, reason):
    count, message, _ = dispatch(**options)
    assert count == 0 and reason in message


def test_fail_on_api_error_or_moved_revision(dispatch):
    with pytest.raises(subprocess.CalledProcessError):
        dispatch(fail=True)
    with pytest.raises(SystemExit, match="differs"):
        dispatch(actual=PREVIOUS)
