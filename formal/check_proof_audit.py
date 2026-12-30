"""Allowlist gate for the native AION Lean proofs. Standard library only.

    python formal/check_proof_audit.py                 # completeness only
    python formal/check_proof_audit.py <axioms.log>    # and the axiom report

The CI step used to grep the `#print axioms` output for `sorryAx` and
`Lean.ofReduceBool` and pass everything else. A declared `axiom`, or
`Lean.trustCompiler`, would have passed that, and so would a new theorem nobody
added to ProofAudit.lean, which is then never axiom-checked at all. This
checks the other way round:

  1. every `theorem`/`lemma` in a module AionFormal.lean imports is listed in
     ProofAudit.lean, and ProofAudit lists nothing else;
  2. given the log, every audited name is reported exactly once;
  3. no reported axiom lies outside Lean's three standard ones.

It parses Lean text, so it can be fooled by unusual layout; the Lake build and
semantic review remain the evidence. It only refuses.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

FORMAL = Path(__file__).resolve().parent
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

_DECL = re.compile(
    r"^(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable)\s+)*"
    r"(?:theorem|lemma)\s+([^\s:({\[]+)")
_REPORT = re.compile(
    r"'([^']+)'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)")


def native_modules(formal: Path = FORMAL) -> list[str]:
    root = (formal / "AionFormal.lean").read_text(encoding="utf-8")
    return [line.split()[1] for line in root.splitlines() if line.startswith("import ")]


def declared_theorems(formal: Path = FORMAL) -> list[str]:
    """Fully qualified theorem names, tracking `namespace`/`end` nesting."""
    names: list[str] = []
    for module in native_modules(formal):
        stack: list[str] = []
        in_comment = 0
        for raw in (formal / f"{module}.lean").read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            in_comment += line.count("/-") - line.count("-/")
            if in_comment > 0 or line.startswith("--"):
                continue
            if m := re.match(r"namespace\s+(\S+)", line):
                stack.append(m.group(1))
            elif (m := re.match(r"end\s+(\S+)", line)) and stack and stack[-1] == m.group(1):
                stack.pop()
            elif m := _DECL.match(line):
                names.append(".".join(stack + [m.group(1)]))
    return names


def audited_names(formal: Path = FORMAL) -> list[str]:
    text = (formal / "ProofAudit.lean").read_text(encoding="utf-8")
    return re.findall(r"^#print axioms\s+(\S+)", text, flags=re.M)


def completeness_failures(formal: Path = FORMAL) -> list[str]:
    declared, audited = declared_theorems(formal), audited_names(formal)
    failures = [f"declared but not audited: {n}" for n in declared if n not in audited]
    failures += [f"audited but not declared: {n}" for n in audited if n not in declared]
    failures += [f"audited twice: {n}" for n in sorted({n for n in audited if audited.count(n) > 1})]
    return failures


def log_failures(log_text: str, formal: Path = FORMAL) -> list[str]:
    log_text = re.sub(r"^\S+Z ", "", log_text, flags=re.M)     # Actions timestamps
    reports: dict[str, list[set[str]]] = {}
    for name, axioms in _REPORT.findall(log_text):
        used = {a.strip() for a in axioms.replace("\n", " ").split(",") if a.strip()}
        reports.setdefault(name, []).append(used)
    failures = []
    for name in audited_names(formal):
        seen = reports.get(name, [])
        if len(seen) != 1:
            failures.append(f"{name}: reported {len(seen)} times, expected once")
            continue
        extra = seen[0] - ALLOWED_AXIOMS
        if extra:
            failures.append(f"{name}: depends on non-standard axioms {sorted(extra)}")
    return failures


def main(argv: list[str]) -> int:
    failures = completeness_failures()
    if argv:
        failures += log_failures(Path(argv[0]).read_text(encoding="utf-8"))
    for failure in failures:
        print(f"::error::{failure}")
    count = len(audited_names())
    print(f"{count} audited theorems; {'FAIL' if failures else 'ok'}"
          + ("" if argv else " (completeness only; no axiom log given)"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
