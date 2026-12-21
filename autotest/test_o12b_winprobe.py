"""Temporary probe, not for develop: run three hand-written LAK transport
models with the USG-Transport executable of the job and report, as warnings,
how each run ends. The test passes whatever the engine does.

- c02_classic_control: transport in the lake, one species (control).
- c05_tb_bct: TRANSPORTBOUNDARY with BCT, one species.
- c27_tab_tb_bct: TABLEINPUT and TRANSPORTBOUNDARY with BCT, one species.
"""

import platform
import shutil
import subprocess
import warnings
from pathlib import Path

import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt

CASES = ("c02_classic_control", "c05_tb_bct", "c27_tab_tb_bct")
SRC = Path(__file__).parent / "o12b_winprobe"


@requires_usgt
@pytest.mark.parametrize("case", CASES)
def test_o12b_winprobe(case, function_tmpdir):
    ws = Path(function_tmpdir) / case
    shutil.copytree(SRC / case, ws)
    try:
        proc = subprocess.run(
            [USGT_EXE, "p.nam"],
            cwd=ws,
            capture_output=True,
            timeout=300,
            check=False,
        )
        rc = proc.returncode
        out = (proc.stdout + proc.stderr).decode("ascii", errors="replace")
    except subprocess.TimeoutExpired as err:
        rc = "timeout"
        out = ((err.stdout or b"") + (err.stderr or b"")).decode(
            "ascii", errors="replace"
        )
    normal = "normal termination" in out.lower()
    lst = ws / "p.list"
    tail = ""
    budget = False
    if lst.exists():
        text = lst.read_text(encoding="ascii", errors="replace")
        budget = "MASS BUDGET" in text.upper()
        tail = " | ".join(s.strip() for s in text.splitlines()[-3:] if s.strip())
    con = ws / "p.con"
    size = con.stat().st_size if con.exists() else -1
    console = " | ".join(s.strip() for s in out.splitlines()[-4:] if s.strip())
    warnings.warn(
        f"WINPROBE case={case} system={platform.system()} "
        f"machine={platform.machine()} exe={Path(USGT_EXE).name} rc={rc} "
        f"normal={normal} mass_budget_in_list={budget} con_bytes={size} "
        f"console_tail=[{console[-300:]}] list_tail=[{tail[-300:]}]",
        UserWarning,
        stacklevel=1,
    )
