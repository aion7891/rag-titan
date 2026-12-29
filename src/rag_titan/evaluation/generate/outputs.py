"""
Write a generated golden set, never over an existing file, and say how it went.

    path = free_path("golden.json")     # golden.json, or golden-v2.json when it exists
    write_outputs(path, records, candidates, quality)

Three files, side by side: golden.json (what load_golden() and evaluate_any() read),
golden.candidates.jsonl (every candidate with its decision and the reason it was dropped), and
golden.quality.json (the numbers of the summary).
"""

import json
from pathlib import Path

from rag_titan.evaluation.generate.rebalance import difficulty_gaps


def free_path(output):
    """The output path, or the first free "-v2", "-v3", ... next to it: a golden set is never
    overwritten, because a reviewed one is hours of work."""
    path = Path(output)
    if not path.exists():
        return path
    number = 2
    while path.with_name(f"{path.stem}-v{number}{path.suffix}").exists():
        number += 1
    return path.with_name(f"{path.stem}-v{number}{path.suffix}")


def write_outputs(path, records, candidates, quality):
    """Write the golden set, the candidates and the quality numbers; return the three paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    trail = path.with_name(f"{path.stem}.candidates.jsonl")
    trail.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in candidates),
                     encoding="utf-8")
    numbers = path.with_name(f"{path.stem}.quality.json")
    numbers.write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
    return path, trail, numbers


def quality_of(candidates, records, plan, calls, stopped):
    """
    The numbers of a generation run: counts, yield, types, styles, difficulty, what is missing.

    Counts, yield and drop reasons are of the written questions; style rewrites (copies of
    accepted ones) are counted by style, and their drops are in the candidates file.
    """
    written = [c for c in candidates if not c.get("requested_style")]
    counts = {decision: sum(c["decision"] == decision for c in written)
              for decision in ("accept", "review", "drop", "surplus")}
    kept = list(records)
    types, levels = {}, {}
    for record in kept:
        types[record["task_type"]] = types.get(record["task_type"], 0) + 1
        if record.get("difficulty"):
            levels[record["difficulty"]] = levels.get(record["difficulty"], 0) + 1
    accepted = {}
    for candidate in written:
        if candidate["decision"] == "accept":
            kind = candidate["record"]["task_type"]
            accepted[kind] = accepted.get(kind, 0) + 1
    short = {kind: wanted - accepted.get(kind, 0) for kind, wanted in plan["types"].items()
             if accepted.get(kind, 0) < wanted}
    reasons = {}
    for candidate in written:
        if candidate["decision"] == "drop":
            # a reason is always set; "unknown" keeps a long run's report if one is not
            reason = (candidate.get("dropped_because") or "unknown").split(":")[0]
            reasons[reason] = reasons.get(reason, 0) + 1
    styles = {}
    for record in kept:
        styles[record.get("style", "natural")] = styles.get(record.get("style", "natural"), 0) + 1
    rewrites = {style: wanted - styles.get(style, 0) for style, wanted in
                (plan.get("styles") or {}).items() if style != "natural"
                and styles.get(style, 0) < wanted}
    return {"wanted": plan["size"], "written": len(kept), "candidates": len(written),
            **counts, "yield": counts["accept"] / len(written) if written else 0.0,
            "planned": {"types": dict(plan["types"]), "styles": dict(plan.get("styles") or {})},
            "top_ups": plan.get("top_ups", 0),
            "hardened": sum(c["decision"] == "hardened" for c in candidates),
            "types": types, "styles": styles, "difficulty": levels,
            "difficulty_target": difficulty_gaps(kept)["target"],
            "short_difficulty": difficulty_gaps(kept)["short"], "short": short,
            "short_styles": rewrites, "drop_reasons": reasons,
            "alternatives": sum(bool(r.get("alternative_evidence")) for r in kept),
            "conflicts": sum("conflict" in (c.get("tags") or []) for c in candidates),
            "moved": dict(plan.get("moved") or {}), "calls": calls, "stopped": stopped}


def summary_text(quality, documents, path):
    """The lines printed after a generation run."""
    lines = [f"Golden set: {quality['written']} questions from {documents} documents "
             f"(yield {quality['yield']:.0%} of {quality['candidates']} candidates)",
             f"  accepted {quality['accept']} · waiting for review {quality['review']} · "
             f"dropped {quality['drop']}"]
    if quality["types"]:
        lines.append("  types: " + ", ".join(f"{k} {v}" for k, v in quality["types"].items()))
    if set(quality.get("styles") or {}) - {"natural"}:
        lines.append("  styles: " + ", ".join(f"{k} {v}" for k, v in quality["styles"].items()))
    if quality["difficulty"]:
        lines.append("  difficulty: " + ", ".join(f"{k} {v}" for k, v in
                                                  sorted(quality["difficulty"].items())))
    if quality.get("hardened") or quality.get("top_ups"):
        lines.append(f"  rebalanced: {quality.get('top_ups', 0)} top-up rounds for short types · "
                     f"{quality.get('hardened', 0)} easy questions reworded to be harder")
    if quality.get("short_difficulty"):
        lines.append("  difficulty short of the 30/40/30 target: " + ", ".join(
            f"{k} {v}" for k, v in quality["short_difficulty"].items())
            + " (some documents only have easy questions)")
    if quality["short"]:
        lines.append("  short of the plan: " + ", ".join(f"{k} {v}" for k, v in
                                                         quality["short"].items()))
    if quality.get("short_styles"):
        lines.append("  rewrites short of the plan: " + ", ".join(
            f"{k} {v}" for k, v in quality["short_styles"].items()))
    if quality.get("moved"):
        lines.append("  too few linked passages, written as one-passage questions: " + ", ".join(
            f"{k} {v}" for k, v in quality["moved"].items()))
    if quality["drop_reasons"]:
        lines.append("  dropped because: " + ", ".join(f"{k} {v}" for k, v in
                                                       quality["drop_reasons"].items()))
    if quality.get("alternatives") or quality.get("conflicts"):
        lines.append(f"  also answered by other passages: {quality['alternatives']} · "
                     f"conflicts (waiting for review): {quality['conflicts']}")
    if quality.get("brief"):
        used = quality["brief"]
        lines.append(f"  brief {used['hash'][:8]}: {used['focus_questions']} from Focus · "
                     f"{used['skipped_passages']} passages skipped · "
                     f"{used['out_of_scope_questions']} out-of-scope questions")
    lines.append("  model calls: " + ", ".join(f"{name} {n['calls']} (cached {n['cached']})"
                                               for name, n in quality["calls"].items()))
    if quality["stopped"]:
        lines.append(f"  stopped early: {quality['stopped']}")
    lines.append(f"Written: {path} (and its .candidates.jsonl and .quality.json)")
    lines.append("Not checked by a person yet: review a sample before you trust the scores.")
    return "\n".join(lines)
