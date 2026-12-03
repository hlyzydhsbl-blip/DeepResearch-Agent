import re
from dataclasses import dataclass
from typing import Iterable, Set


CITATION_PATTERN = re.compile(r"\[(DOC-[A-Z0-9]+|WEB-[A-Z0-9]+|SQL-[A-Z0-9-]+)\]")


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    cited_ids: Set[str]
    unverified_ids: Set[str]
    message: str


def verify_citations(report: str, verified_source_ids: Iterable[str]) -> VerificationResult:
    cited_ids = set(CITATION_PATTERN.findall(report))
    if not cited_ids:
        return VerificationResult(
            passed=False,
            cited_ids=set(),
            unverified_ids=set(),
            message="报告没有包含可识别的来源引用。",
        )

    unverified_ids = cited_ids - set(verified_source_ids)
    if unverified_ids:
        return VerificationResult(
            passed=False,
            cited_ids=cited_ids,
            unverified_ids=unverified_ids,
            message=f"报告引用了未检索到的来源：{sorted(unverified_ids)}。",
        )

    return VerificationResult(
        passed=True,
        cited_ids=cited_ids,
        unverified_ids=set(),
        message=f"引用核验通过，共核验 {len(cited_ids)} 个来源。",
    )
