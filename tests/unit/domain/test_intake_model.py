import json
from datetime import date
from pathlib import Path

from dme.domain.models import Intake


def test_intake_loads_the_eleanor_fixture(repo_root: Path) -> None:
    raw = (repo_root / "data/intake/eleanor.json").read_text(encoding="utf-8")

    intake = Intake.model_validate_json(raw)

    assert intake.patient.name == "Eleanor Martinez"
    assert intake.synthetic.dob == date(1954, 3, 17)
    assert intake.pcp.phone == "(312) 555-0198"
    assert json.loads(intake.model_dump_json())["synthetic"]["dob"] == "1954-03-17"
