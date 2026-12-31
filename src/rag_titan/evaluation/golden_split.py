"""
Split a golden set into a tuning part and a held-out test part, with no leaks between them.

    split = split_golden(records, test=0.3, seed=0)
    split["tune"], split["test"]      # tune your settings on one, score once on the other

Tuning settings on the questions you score with makes the score look better than it is. A
split keeps a part aside. Rules, all by code:
    - each question type is split in the same proportion (fact 30% test, multi_hop 30%, ...),
      as near as the groups allow: a group goes to the test part when that brings the
      types closer to their wanted counts, or leaves them as close and brings the total
      closer (so a small set whose groups mix types still gets a test part);
    - questions that share an evidence passage (or one is a style rewrite of the other) are
      one group and go to the same side, or the test part would be answered by tuning;
    - which group goes where is decided by a hash of the seed and the group, so the same
      file and seed always give the same split;
    - critical questions go to both parts: a release must pass them either way.
"""

import hashlib

from rag_titan.evaluation.critical import critical_ids
from rag_titan.evaluation.golden_score.parts import question_type

LINK_KEYS = ("expected_evidence", "alternative_evidence")
ALL = ("all",)          # the key of the whole test part's count (a tuple: never a type name)


def split_golden(records, test=0.3, seed=0):
    """
    Return {"tune", "test", "critical", "groups", "by_type"} for the golden questions.

    Args:
        records: the golden questions (checked with load_golden()).
        test: the share of each question type that goes to the test part (0 to 1).
        seed: a whole number; another seed gives another split.
    """
    if isinstance(test, bool) or not isinstance(test, (int, float)) or not 0 < test < 1:
        raise ValueError(f"test must be a share between 0 and 1, like 0.3, got {test!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be a whole number, got {seed!r}")
    critical = set(critical_ids(records))
    rest = [record for record in records if record["id"] not in critical]
    if len(rest) < 2:
        raise ValueError("a split needs at least 2 questions that are not critical")
    groups = evidence_groups(rest)
    totals = _type_counts(rest)
    targets = {name: round(test * count) for name, count in totals.items()}
    targets[ALL] = round(test * len(rest))         # the whole test part counts too
    placed, chosen = dict.fromkeys(targets, 0), set()
    for group in sorted(groups, key=lambda group: _rank(seed, group)):
        counts = {**_type_counts(group), ALL: len(group)}
        after = {name: placed[name] + counts.get(name, 0) for name in placed}
        if _off(after, targets) < _off(placed, targets):      # types first, then the total
            chosen.update(record["id"] for record in group)
            placed = after
    by_type = {name: {"tune": totals[name] - placed[name], "test": placed[name]}
               for name in totals}
    keep = [record for record in records if record["id"] in critical]
    return {"tune": [record for record in rest if record["id"] not in chosen] + keep,
            "test": [record for record in rest if record["id"] in chosen] + keep,
            "critical": len(critical), "groups": sum(len(group) > 1 for group in groups),
            "by_type": by_type}


def evidence_groups(records):
    """
    Group the questions that must stay together: shared evidence, or a style rewrite.

    Args:
        records: the golden questions.

    Returns:
        A list of groups (lists of records, in file order), in the order of their first record.
    """
    parent = {record["id"]: record["id"] for record in records}

    def root(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    owners = {}
    for record in records:
        original = (record.get("provenance") or {}).get("variant_of")
        if original in parent:
            parent[root(record["id"])] = root(original)
        for place in _places(record):
            key = place if place[0] == "quote" else place[:2]     # a quote, or a document
            for other_id, other in owners.get(key, []):
                if _touch(place, other):
                    parent[root(record["id"])] = root(other_id)
            owners.setdefault(key, []).append((record["id"], place))
    groups = {}
    for record in records:
        groups.setdefault(root(record["id"]), []).append(record)
    return list(groups.values())


def _places(record):
    """("quote", text) for each quote, ("span", doc_id, start, end) for each span."""
    places = []
    for key in LINK_KEYS:
        for item in record.get(key) or []:
            if isinstance(item, dict) and "start" in item:
                places.append(("span", item["doc_id"], item["start"], item["end"]))
            else:
                text = item.get("quote") if isinstance(item, dict) else item
                places.append(("quote", " ".join(str(text).lower().split())))
    return places


def _touch(place, other):
    """True when two places are the same quote, or spans of one document that overlap."""
    if place[0] == "quote":
        return place == other
    return place[2] < other[3] and other[2] < place[3]


def _type_counts(records):
    """{question type: how many}; questions without a type count as "untyped"."""
    counts = {}
    for record in records:
        name = question_type(record) or "untyped"
        counts[name] = counts.get(name, 0) + 1
    return counts


def _off(placed, targets):
    """(how far each type is from its wanted count, added up; how far the total is): compared
    as a pair, the total only decides between draws of the types."""
    types = sum(abs(placed[name] - targets[name]) for name in targets if name != ALL)
    return types, abs(placed[ALL] - targets[ALL])


def _rank(seed, group):
    """The place of a group in the draw: a hash of the seed and its first id."""
    text = f"{seed}:{group[0]['id']}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
