from pydantic import Field, JsonValue

from dme.domain import events as ev
from dme.domain.models import ActivityKind, ActivitySubject, DomainModel, Workstream
from dme.domain.state import CaseState, next_activity_key


class FaxJob(DomainModel):
    to_number: str = Field(min_length=1)
    document_text: str
    on_sent: ev.EventPayload


class SmsJob(DomainModel):
    to_number: str
    on_sent: ev.PatientMessageSent


def start_job(
    state: CaseState,
    workstream: Workstream,
    subject: ActivitySubject,
    job: FaxJob | SmsJob,
) -> ev.StartActivity:
    activity_input: dict[str, JsonValue] = job.model_dump(mode="json")
    return ev.StartActivity(
        workstream=workstream,
        key=next_activity_key(state, subject),
        kind=subject.kind,
        target_id=subject.target_id,
        input=activity_input,
    )


def fax_subject(target_id: str) -> ActivitySubject:
    return ActivitySubject(kind=ActivityKind.SEND_FAX, target_id=target_id)
