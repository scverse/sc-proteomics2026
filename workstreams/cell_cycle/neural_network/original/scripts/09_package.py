"""Pack the finished report, the hackathon notebooks, the re-analysis scripts, figures and result tables
into one zip, laid out so the report's relative links work once it is unpacked:

  hackathon_report/hackathon.html, notebooks/*.ipynb, scripts/*.py, figures/*, results/*.csv
"""
import shutil
import zipfile
from pathlib import Path

PROJECT = Path("/data/output/folder")
ROOT = "hackathon_report"
out = Path("hackathon_report.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write("reports/hackathon.html", f"{ROOT}/hackathon.html")
    for f in sorted(PROJECT.glob("*.ipynb")):
        z.write(f, f"{ROOT}/notebooks/{f.name}")
    for f in sorted(Path("scripts").glob("*.py")):
        z.write(f, f"{ROOT}/scripts/{f.name}")
    for f in sorted(Path("figures").iterdir()):
        if f.suffix in {".png", ".svg", ".pdf"}:
            z.write(f, f"{ROOT}/figures/{f.name}")
    for f in sorted(Path("results").glob("*.csv")):
        z.write(f, f"{ROOT}/results/{f.name}")
shutil.copy2(out, PROJECT / out.name)
with zipfile.ZipFile(out) as z:
    names = z.namelist()
print(f"{out} ({out.stat().st_size / 1e6:.1f} MB, {len(names)} files) copied to {PROJECT / out.name}")
