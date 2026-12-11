"""One-command CPU reproduction of all paper statistics, tables, and vector figures."""

from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "verify_tables.py",
    "build_fig2_fig3_flowcharts.py",
    "build_fig4_results.py",
    "build_fig5_affine.py",
]

for script in SCRIPTS:
    print(f"==> Running {script} ...")
    subprocess.run([sys.executable, str(HERE / script)], check=True)

print("ALL PAPER TABLES AND VECTOR FIGURES REPRODUCED SUCCESSFULLY.")
