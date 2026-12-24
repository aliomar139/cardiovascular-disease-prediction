"""Build a self-contained current-work ZIP, excluding archives and caches."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "deliverables/Cardiovascular_Disease_Prediction_Submission.zip"
TEMPORARY = ROOT / ".build/submission-candidate.zip"


def package():
    files = [ROOT / name for name in ["README.md", "LICENSE", "CONTRIBUTING.md", "CHANGELOG.md", "requirements.txt"]]
    for folder in ["config", "data", "src", "models", "results", "notebooks", "docs", "demo", "tests"]:
        files.extend(path for path in (ROOT / folder).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts and ".ipynb_checkpoints" not in path.parts and path.suffix not in [".pyc", ".pyo"])
    files.extend(ROOT / "scripts" / name for name in ["import_dataset.py", "run_project.py", "build_notebooks.py", "export_demo.py", "build_presentation.ps1", "build_presentation.py", "verify_project.py", "package_project.py"])
    presentation = ROOT / "deliverables/Cardiovascular_Disease_Prediction_Presentation.pptx"
    files.append(presentation)
    slide_source = ROOT / "deliverables/Cardiovascular_Disease_Prediction_Slides.html"
    if slide_source.exists():
        files.append(slide_source)
    readable_report = ROOT / "deliverables/Cardiovascular_Disease_Prediction_Report.html"
    if readable_report.exists():
        files.append(readable_report)
    if not presentation.exists():
        raise FileNotFoundError("Publish the validated presentation before packaging.")
    files = sorted(set(files))
    TEMPORARY.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(TEMPORARY, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(TEMPORARY) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert all(not name.startswith(("archive/", "venv/", ".build/")) for name in names)
        for path in files:
            assert archive.read(path.relative_to(ROOT).as_posix()) == path.read_bytes()
    TEMPORARY.replace(TARGET)
    print(f"Submission verified: {len(files)} current-work files, {TARGET.stat().st_size:,} bytes")
    return TARGET


if __name__ == "__main__":
    package()
