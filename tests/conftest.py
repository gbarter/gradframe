import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# `make` puts the extension next to the sources: test those.  Otherwise test the installed
# package, which the sources would hide when pytest runs from the root of the repository.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT]
if any((ROOT / "gradframe").glob("_core*")):
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def pytest_report_header():
    import gradframe
    return f"gradframe: {Path(gradframe.__file__).parent}"


def pytest_terminal_summary(terminalreporter):
    """On GitHub, show the outcome and any failures on the summary page of the run."""
    if "GITHUB_ACTIONS" not in os.environ:
        return
    stats = terminalreporter.stats
    counts = ", ".join(f"{len(stats[k])} {k}" for k in ("passed", "failed", "error", "skipped") if k in stats)
    terminalreporter.write_line(f"\n::notice title=Tests::{counts}")
    for r in (stats.get("failed", []) + stats.get("error", []))[:8]:
        text = str(r.longrepr)[-1500:].replace("%", "%25").replace("\r", "").replace("\n", "%0A")
        terminalreporter.write_line(f"::error title={r.nodeid.replace('::', ' ')}::{text}")
