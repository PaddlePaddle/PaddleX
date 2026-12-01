"""Module-scope diagnostics hook (CI runner inventory).

Prints GPU identity at the end of a pytest session so the CI job log records
which accelerator the self-hosted runner actually exposes.
"""
import subprocess


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    try:
        out = subprocess.run(
            ["bash", "-lc",
             "nvidia-smi -L; "
             "nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader"],
            capture_output=True, text=True, timeout=180)
        text = (out.stdout or "") + (out.stderr or "")
    except Exception as exc:  # never break the suite because of diagnostics
        text = "canary error: %r" % (exc,)
    terminalreporter.write_line("R09_CANARY_TERM_BEGIN")
    for line in text.splitlines():
        terminalreporter.write_line(line)
    terminalreporter.write_line("R09_CANARY_TERM_END")
