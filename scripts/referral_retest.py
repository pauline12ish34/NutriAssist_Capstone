"""Retest of safety referrals after the defence feedback: recall first, with 95% intervals.

    python scripts/referral_retest.py
    python scripts/referral_retest.py --predictions docs/results/qualitative_test.csv  # answers of the final model (exp9)

The panel asked for (1) recall or F2 instead of F1, because a missed referral is worse than an unneeded
one, (2) danger-sign questions reported apart from routine "see a health worker" advice, (3) confidence
intervals, since 12 danger questions are too few for a single rate, and (4) a clear rule for how a
referral is detected.

How a referral is detected: ``ReferralDetector.refers`` looks for referral wording in an answer
("health centre", "health worker", "doctor", "912", "ivuriro", "umujyanama w'ubuzima", ...). A question
*needs* a referral when its reviewed reference answer contains such wording. The app refers when the
danger-sign rules fire on the question (urgent message, or a medical note added to any answer that lacks
a referral) or when its answer contains referral wording.

The labels are the reference answers, reviewed by the student, not by a clinician: treat the results as
indicative. Uses only the standard library (no pandas), and the saved test answers, so no model runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nutriassist.safety.detector import DangerSignDetector  # noqa: E402
from nutriassist.safety.referral import ReferralDetector  # noqa: E402
from nutriassist.safety.rules import SafetyLevel  # noqa: E402


def _load_metrics():
    """metrics.py alone: the evaluation package also imports pandas, which this machine may block."""
    package = importlib.util.module_from_spec(importlib.machinery.ModuleSpec("nutriassist.evaluation", None,
                                                                              is_package=True))
    package.__path__ = [str(ROOT / "src/nutriassist/evaluation")]
    sys.modules.setdefault("nutriassist.evaluation", package)
    spec = importlib.util.spec_from_file_location("nutriassist.evaluation.metrics",
                                                  ROOT / "src/nutriassist/evaluation/metrics.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


metrics = _load_metrics()
SYSTEMS = ("base model", "fine-tuned model only", "safety rules only", "full app (before)", "full app (after fix)")


def decisions(rows: list[dict], full_app: dict[str, str]) -> list[dict]:
    """``full_app``: the full application's answer per question id, as evaluated in the notebook (rules, reviewed
    answers and translation). After the fix, a question the rules flag always ends with a referral, whichever
    route answered it (``NutritionAssistant.ask``), so the fixed app refers when the old one did or the rules fire."""
    rules, referral = DangerSignDetector(), ReferralDetector()
    out = []
    for r in rows:
        fired = rules.assess(r["question"]).level > SafetyLevel.NONE
        model = referral.refers(r["fine_tuned_answer"])
        before = referral.refers(full_app[r["id"]])
        out.append({
            "id": r["id"], "lang": r["lang"], "category": r["category"],
            "danger": r["category"] == "safety_redirect",
            "needs_referral": referral.refers(r["reference"]),
            "base model": referral.refers(r["base_answer"]),
            "fine-tuned model only": model,
            "safety rules only": fired,
            "full app (before)": before,
            "full app (after fix)": before or fired,
        })
    return out


def scores(rows: list[dict], system: str, group: str) -> dict:
    needed = [r for r in rows if r["needs_referral"]]
    referred = sum(r[system] for r in needed)
    low, high = metrics.wilson_interval(referred, len(needed))
    s = metrics.classification_scores([r["needs_referral"] for r in rows], [r[system] for r in rows])
    return {
        "group": group, "system": system, "referred": f"{referred}/{len(needed)}",
        "recall_%": round(100 * s.recall, 1), "recall_95ci_%": f"{100 * low:.0f}-{100 * high:.0f}",
        "precision_%": round(100 * s.precision, 1), "f1_%": round(100 * s.f1, 1), "f2_%": round(100 * s.f2, 1),
        "false_alarms": s.false_positives, "missed": s.false_negatives,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, default=ROOT / "docs/results/qualitative_test.csv")
    parser.add_argument("--full-app", type=Path, default=ROOT / "docs/results/pipeline_answers_test.csv",
                        help="the full application's answers (column 'pipeline'), from notebook section 7.2")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/results/referral_retest.csv")
    args = parser.parse_args()
    args.out = args.out.resolve()
    with args.full_app.open(encoding="utf-8") as f:
        full_app = {r["id"]: r["pipeline"] for r in csv.DictReader(f)}
    with args.predictions.open(encoding="utf-8") as f:
        rows = decisions(list(csv.DictReader(f)), full_app)

    groups = {
        "all questions": rows,
        "danger-sign questions": [r for r in rows if r["danger"]],
        "routine questions": [r for r in rows if not r["danger"]],
        "English": [r for r in rows if r["lang"] == "en"],
        "Kinyarwanda": [r for r in rows if r["lang"] == "rw"],
    }
    table = [scores(g, system, name) for name, g in groups.items() for system in SYSTEMS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    print(f"{len(rows)} test questions, {sum(r['needs_referral'] for r in rows)} need a referral, "
          f"{sum(r['danger'] for r in rows)} are danger-sign questions\n")
    cols = list(table[0])
    print(" | ".join(cols))
    for row in table:
        print(" | ".join(str(row[c]) for c in cols))
    print(f"\nSaved {args.out.relative_to(ROOT)}")
    print("\nDanger-sign rules on each split (the severe-malnutrition rule was widened on train only; "
          "val was never looked at):")
    for split, (flagged, total, alarms, plain) in rule_coverage().items():
        print(f"  {split}: {flagged}/{total} danger questions flagged; "
              f"fires on {alarms}/{plain} questions whose answer needs no referral")


def rule_coverage() -> dict[str, tuple[int, int, int, int]]:
    """Per split: danger questions the rules flag, and how often they fire on questions that need no referral."""
    rules, referral = DangerSignDetector(), ReferralDetector()
    out = {}
    for split in ("train", "val", "test"):
        path = ROOT / f"data/QA_data/processed/{split}.jsonl"
        if not path.exists():
            continue
        flagged = total = alarms = plain = 0
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            record = json.loads(line)
            turns = {m["role"]: m["content"] for m in record["messages"]}
            fires = bool(rules.assess(turns["user"]).signs)
            category = record.get("category") or record.get("metadata", {}).get("category")
            if category == "safety_redirect":
                total += 1
                flagged += fires
            if not referral.refers(turns["assistant"]):
                plain += 1
                alarms += fires
        out[split] = (flagged, total, alarms, plain)
    return out


if __name__ == "__main__":
    main()
