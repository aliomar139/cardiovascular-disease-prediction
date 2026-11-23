"""Convert the official Kaggle CSV to the exact input format used by this project."""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data/raw/cardio.csv"


def import_dataset(source: Path) -> None:
    expected_fingerprint = json.loads(
        (ROOT / "config/project.json").read_text(encoding="utf-8")
    )["source_sha256"]
    with source.open(encoding="utf-8-sig", newline="") as input_file:
        source_rows = csv.reader(input_file, delimiter=";")
        header = next(source_rows, [])
        if "weight" not in header:
            raise ValueError("Open the original cardio_train.csv from the Kaggle download.")

        weight_column = header.index("weight")
        buffer = StringIO(newline="")
        course_rows = csv.writer(buffer, lineterminator="\r\n")
        course_rows.writerow(header)
        for row in source_rows:
            row[weight_column] = format(Decimal(row[weight_column]).normalize(), "f")
            course_rows.writerow(row)

    course_csv = buffer.getvalue().encode("utf-8")
    if sha256(course_csv).hexdigest() != expected_fingerprint:
        raise ValueError("The normalized CSV differs from the dataset used in the course.")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    if DESTINATION.exists() and DESTINATION.read_bytes() != course_csv:
        raise FileExistsError(f"Move the existing file before importing: {DESTINATION}")
    if not DESTINATION.exists():
        DESTINATION.write_bytes(course_csv)
    print(f"Dataset ready at {DESTINATION.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the extracted cardio_train.csv")
    import_dataset(parser.parse_args().source)
