import hashlib
from dataclasses import dataclass
from pathlib import Path

from dme.llm.roles import LlmRole

PROMPT_VERSION_HEX_LENGTH = 12
TEMPLATE_SUFFIX = ".md"


class PromptTemplateError(Exception):
    pass


@dataclass(frozen=True)
class PromptTemplate:
    text: str
    version: str


class PromptRegistry:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def template(self, role: LlmRole) -> PromptTemplate:
        path = self._directory / f"{role.value.lower()}{TEMPLATE_SUFFIX}"
        if not path.is_file():
            raise PromptTemplateError(f"no prompt template for role {role}: {path} is missing")
        content = path.read_bytes()
        version = hashlib.sha256(content).hexdigest()[:PROMPT_VERSION_HEX_LENGTH]
        return PromptTemplate(text=content.decode("utf-8"), version=version)
