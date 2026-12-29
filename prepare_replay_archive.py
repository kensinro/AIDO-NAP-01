from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
SIM = ROOT / "simulation"
OUT = ROOT / "Computational_Evidence" / "Simulation_Evidence.zip"
FILES = (
    "protocol.json", "run.py", "summarize.py", "verify_observations.py",
    "replicates.csv", "truth.csv", "summary.csv", "contrasts.csv",
    "gaps.csv", "observations.npz",
)
missing = [name for name in FILES if not (SIM / name).is_file()]
if missing:
    raise SystemExit("Generate simulation outputs first; missing: " + ", ".join(missing))
OUT.parent.mkdir(parents=True, exist_ok=True)
(ROOT / "Figures").mkdir(exist_ok=True)
with ZipFile(OUT, "w", ZIP_DEFLATED) as archive:
    for name in FILES:
        archive.write(SIM / name, name)
print(OUT)
