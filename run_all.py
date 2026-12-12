"""Run the whole BE FY project pipeline, in order.

    python run_all.py

Steps:
  1-3  clean the raw Works Completed / Recommended / Sanctioned CSVs  (notebooks/)
  4    integrate them into the master dataset + data-quality report   (notebooks/)
  5    build ML tables: master_works_v2, mp_summary, vendor_summary   (ML_Dev/Code/merge_mplads_raw.py)
  6    anomaly detection (Robust Z-score + Isolation Forest)          (ML_Dev/Code/isolation.ipynb)
       -> writes ML_Dev/flagged_works.csv

Needs: pip install -r requirements.txt
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "executed_notebooks"   # executed copies of the notebooks (git-ignored)

NOTEBOOKS = [
    ("1/6 Clean completed works",   "notebooks/work_completed_data_cleaning.ipynb"),
    ("2/6 Clean recommended works", "notebooks/work_recommended_data_cleaning.ipynb"),
    ("3/6 Clean sanctioned works",  "notebooks/work_sanctioned_data_cleaning.ipynb"),
    ("4/6 Integrate datasets",      "notebooks/01_integrating_data.ipynb"),
]
SCRIPT = ("5/6 Build ML tables", "ML_Dev/Code/merge_mplads_raw.py")
ML_NB = ("6/6 Anomaly detection", "ML_Dev/Code/isolation.ipynb")


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode:
        sys.exit(f"\nFAILED: {' '.join(map(str, cmd))}")


def run_nb(label, rel):
    print(f"\n=== {label}: {rel}", flush=True)
    nb = ROOT / rel
    OUT.mkdir(exist_ok=True)
    # notebooks use relative paths, so execute them from their own folder
    run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
         nb.name, "--output-dir", str(OUT), "--output", nb.name], cwd=nb.parent)


def main():
    t0 = time.time()
    for label, rel in NOTEBOOKS:
        run_nb(label, rel)
    print(f"\n=== {SCRIPT[0]}: {SCRIPT[1]}", flush=True)
    run([sys.executable, SCRIPT[1]], cwd=ROOT)
    run_nb(*ML_NB)
    print(f"\nAll done in {time.time() - t0:.0f}s. Key outputs:")
    for f in ["data/processed/mplads_master_dataset.csv", "reports/mplads_data_quality_report.csv",
              "ML_Dev/master_works_v2.csv", "ML_Dev/mp_summary.csv",
              "ML_Dev/vendor_summary.csv", "ML_Dev/flagged_works.csv"]:
        print("  ", f)


if __name__ == "__main__":
    main()
