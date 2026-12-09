from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from dme.cli.compose import Run, RunConfig, build_run, scenario_path
from dme.domain import events as ev
from dme.domain.ids import SupplierId
from dme.domain.models import CallPurpose, DomainModel, SupplierContactStatus

NORTHSIDE = "northside-careplus-equipment"
PRAIRIE = "prairie-state-medical-supply"
BELMONT = "belmont-medical-equipment"


async def open_scenario(name_or_path: str | Path) -> Run:
    run = await build_run(RunConfig(scenario_path(str(name_or_path))))
    run.open_case()
    return run


async def run_scenario(name_or_path: str | Path) -> Run:
    run = await open_scenario(name_or_path)
    await run.run()
    return run


def payloads[P: DomainModel](run: Run, kind: type[P]) -> list[P]:
    return [e.payload for e in run.events() if isinstance(e.payload, kind)]


def status_of(run: Run, supplier_id: str) -> SupplierContactStatus:
    return run.state().suppliers[SupplierId(supplier_id)].status


def calls_to(run: Run, supplier_id: str, purpose: CallPurpose) -> list[ev.CallCompleted]:
    return [
        call
        for call in payloads(run, ev.CallCompleted)
        if call.counterparty_id == supplier_id and call.purpose is purpose
    ]


def scenario_variant(tmp_path: Path, base: str, edit: Any) -> Path:
    raw = yaml.safe_load(scenario_path(base).read_text(encoding="utf-8"))
    edit(raw)
    target = tmp_path / f"{base}-variant.yaml"
    target.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return target


def agent_texts(call: ev.CallCompleted) -> Iterable[str]:
    return (turn.text for turn in call.transcript if turn.speaker.value == "AGENT")
