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
    """The numbers of a generation run: counts, yield, types, difficulty and what is missing."""
    counts = {decision: sum(c["decision"] == decision for c in candidates)
              for decision in ("accept", "review", "drop", "surplus")}
    kept = list(records)
    types, levels = {}, {}
    for record in kept:
        types[record["task_type"]] = types.get(record["task_type"], 0) + 1
        if record.get("difficulty"):
            levels[record["difficulty"]] = levels.get(record["difficulty"], 0) + 1
    accepted = {}
    for candidate in candidates:
        if candidate["decision"] == "accept":
            kind = candidate["record"]["task_type"]
            accepted[kind] = accepted.get(kind, 0) + 1
    short = {kind: wanted - accepted.get(kind, 0) for kind, wanted in plan["types"].items()
             if accepted.get(kind, 0) < wanted}
    reasons = {}
    for candidate in candidates:
        if candidate["decision"] == "drop":
            reason = candidate["dropped_because"].split(":")[0]
            reasons[reason] = reasons.get(reason, 0) + 1
    return {"wanted": plan["size"], "written": len(kept), "candidates": len(candidates),
            **counts, "yield": counts["accept"] / len(candidates) if candidates else 0.0,
            "types": types, "difficulty": levels, "short": short, "drop_reasons": reasons,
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
    if quality["difficulty"]:
        lines.append("  difficulty: " + ", ".join(f"{k} {v}" for k, v in
                                                  sorted(quality["difficulty"].items())))
    if quality["short"]:
        lines.append("  short of the plan: " + ", ".join(f"{k} {v}" for k, v in
                                                         quality["short"].items()))
    if quality.get("moved"):
        lines.append("  too few linked passages, written as one-passage questions: " + ", ".join(
            f"{k} {v}" for k, v in quality["moved"].items()))
    if quality["drop_reasons"]:
        lines.append("  dropped because: " + ", ".join(f"{k} {v}" for k, v in
                                                       quality["drop_reasons"].items()))
    if quality.get("alternatives") or quality.get("conflicts"):
        lines.append(f"  also answered by other passages: {quality['alternatives']} · "
                     f"conflicts (waiting for review): {quality['conflicts']}")
    lines.append("  model calls: " + ", ".join(f"{name} {n['calls']} (cached {n['cached']})"
                                               for name, n in quality["calls"].items()))
    if quality["stopped"]:
        lines.append(f"  stopped early: {quality['stopped']}")
    lines.append(f"Written: {path} (and its .candidates.jsonl and .quality.json)")
    lines.append("Not checked by a person yet: review a sample before you trust the scores.")
    return "\n".join(lines)
