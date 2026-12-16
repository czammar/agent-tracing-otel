"""Verify eval dataset evidence really appears in the converted report.

Every case carries an ``evidence`` list of literal strings (figures
or names) that must occur in data/femsa-annual-report-2024.md.
Derived calculation answers are checked through their operands,
which are the evidence entries. Exits non-zero on any miss.
"""

import json
import sys
from pathlib import Path

BASE = Path(__file__).parent
DATASET_PATH = BASE / "evals" / "dataset.json"
DOCUMENT_PATH = BASE / "data" / "femsa-annual-report-2024.md"


def verify(dataset_path: Path = DATASET_PATH,
           document_path: Path = DOCUMENT_PATH) -> list[str]:
    """Check every evidence string against the document.

    Args:
        dataset_path: Eval dataset JSON.
        document_path: Converted report Markdown.

    Returns:
        List of "case_id: missing evidence" strings, empty if clean.
    """
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    document = document_path.read_text(encoding="utf-8").lower()
    missing = []
    for case in dataset["cases"]:
        for evidence in case.get("evidence", []):
            if evidence.lower() not in document:
                missing.append(f"{case['id']}: {evidence!r} not in document")
    return missing


def main() -> None:
    """Run verification and exit non-zero if any evidence is missing."""
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    missing = verify()
    print(f"{len(dataset['cases'])} eval cases, "
          f"{sum(len(c.get('evidence', [])) for c in dataset['cases'])} "
          "evidence strings checked")
    if missing:
        print("\n".join(missing))
        sys.exit(1)
    print("toda la evidencia está en el documento convertido")


if __name__ == "__main__":
    main()
