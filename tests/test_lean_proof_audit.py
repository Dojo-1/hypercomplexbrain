"""The Lean axiom gate refuses by allowlist, and ProofAudit covers every theorem.

The CI step it replaces failed only on `sorryAx` or `Lean.ofReduceBool`. A
declared axiom, `Lean.trustCompiler`, or a theorem left out of ProofAudit.lean
passed it. These run without a Lean toolchain: the live check is on the text,
and the log checks use synthetic `#print axioms` output.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("check_proof_audit",
                                               ROOT / "formal" / "check_proof_audit.py")
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def _formal(tmp_path, audited=("Demo.one", "Demo.two")):
    (tmp_path / "AionFormal.lean").write_text("import Demo\n", encoding="utf-8")
    (tmp_path / "Demo.lean").write_text(
        "namespace Demo\n"
        "/-- a docstring mentioning theorem fake -/\n"
        "theorem one : True := trivial\n"
        "-- theorem commented : True := trivial\n"
        "lemma two : True := trivial\n"
        "end Demo\n", encoding="utf-8")
    (tmp_path / "ProofAudit.lean").write_text(
        "import AionFormal\n" + "".join(f"#print axioms {n}\n" for n in audited),
        encoding="utf-8")
    return tmp_path


def test_every_native_theorem_is_audited_on_the_live_tree():
    assert gate.completeness_failures() == []
    assert len(gate.audited_names()) >= 140


def test_a_theorem_left_out_of_proof_audit_is_refused(tmp_path):
    formal = _formal(tmp_path, audited=("Demo.one",))
    assert gate.completeness_failures(formal) == ["declared but not audited: Demo.two"]


def test_comments_and_docstrings_are_not_theorems(tmp_path):
    assert gate.declared_theorems(_formal(tmp_path)) == ["Demo.one", "Demo.two"]


def test_standard_axioms_pass_including_a_wrapped_list(tmp_path):
    formal = _formal(tmp_path)
    log = ("'Demo.one' depends on axioms: [propext,\n Classical.choice, Quot.sound]\n"
           "'Demo.two' does not depend on any axioms\n")
    assert gate.log_failures(log, formal) == []


def test_a_declared_axiom_is_refused_although_the_old_grep_passed_it(tmp_path):
    formal = _formal(tmp_path)
    log = ("'Demo.one' depends on axioms: [propext, Demo.convenient]\n"
           "'Demo.two' does not depend on any axioms\n")
    assert "sorryAx" not in log and "ofReduceBool" not in log
    assert gate.log_failures(log, formal) == [
        "Demo.one: depends on non-standard axioms ['Demo.convenient']"]


def test_sorry_and_compiler_trust_are_refused(tmp_path):
    formal = _formal(tmp_path)
    log = ("'Demo.one' depends on axioms: [sorryAx]\n"
           "'Demo.two' depends on axioms: [Lean.ofReduceBool, Lean.trustCompiler]\n")
    failures = gate.log_failures(log, formal)
    assert len(failures) == 2 and "sorryAx" in failures[0] and "trustCompiler" in failures[1]


def test_a_theorem_missing_from_the_log_is_refused(tmp_path):
    formal = _formal(tmp_path)
    assert gate.log_failures("'Demo.one' does not depend on any axioms\n", formal) == [
        "Demo.two: reported 0 times, expected once"]
