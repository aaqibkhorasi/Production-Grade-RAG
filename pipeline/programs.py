"""Loan programs named in a heading or a question.

The fee notice and the SOP describe several 7(a) sub-programs in near-identical
words: the "Upfront Fee for 7(a) WCP Loans" section and the standard short-term
fee both talk about 7(a) loans, maturities of 12 months or less and a 0.25%
fee. The reranker scores them within a few hundredths of each other and has put
the WCP section first for a question about standard 7(a) loans.

Headings say which program a section is about, so the program is read from a
chunk's own section heading and compared with the programs the question names. A
chunk about a program the question never mentions is dropped (see
pipeline/retrieve.py for when).
"""

from __future__ import annotations

import re

# Order does not matter; a heading may name several programs. 504 is left out:
# the SOP's title and its core section ("7(a) and 504") head almost every SOP
# chunk, so a 504 tag would mark nearly all of them. Patterns are
# case-insensitive. EWCP and WCP are kept apart by the word boundary ("EWCP"
# does not match \bWCP\b), and SBA Express by requiring "SBA" in front, since
# "Export Express" is a different program. MARC and IT match in capitals only,
# so "Marc" or "it loans" in a question is not read as a program.
PROGRAM_PATTERNS: dict[str, str] = {
    "WCP": r"\bWCP\b|working capital pilot",
    "EWCP": r"\bEWCP\b|export working capital",
    "MARC": r"(?-i:\bMARC\b)|manufacturers.{0,3}access to revolving",
    "CAPLines": r"\bCAPLines?\b",
    "SBA Express": r"\bSBA Express\b",
    "Export Express": r"\bExport Express\b",
    "International Trade": r"\bInternational Trade\b|(?-i:\bIT\b) loans?",
    "7(a) Small": r"\b7\(a\) Small\b",
    "Community Advantage": r"\bCommunity Advantage\b",
}

_COMPILED = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in PROGRAM_PATTERNS.items()}


def programs_in(text: str) -> frozenset[str]:
    return frozenset(name for name, pattern in _COMPILED.items() if pattern.search(text or ""))


def section_heading(heading_path: str) -> str:
    """The chunk's own heading: the last part of its " > "-joined path."""
    return (heading_path or "").rsplit(" > ", 1)[-1]


def is_other_program(heading_path: str, asked: frozenset[str]) -> bool:
    """True when the chunk's own section heading names one or more programs and
    the question names none of them. A heading that names no program is never
    "other".

    Only the last heading counts, not the chapters above it. The SOP's program
    chapters (CAPLines, International Trade, ...) restate general rules under
    plain headings such as "Underwriting"; those copies are still relevant to a
    question that names no program. A section whose own heading names the
    program ("Upfront Fee for 7(a) WCP Loans") is the program-specific rule."""
    named = programs_in(section_heading(heading_path))
    return bool(named) and not (named & asked)
