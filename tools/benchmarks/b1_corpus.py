"""
The B1 planted corpus: short product sheets rendered from a table of facts.

    documents, facts = build_corpus(count=120, seed=7)

Every product, value and person is made up, so a model cannot know an answer from training:
the documents are the only source. Each fact records its product, attribute, the values a
correct answer must contain and where its sentence is in the document, so a generated
question can be checked by code. Some attributes are left out of each sheet on purpose
(they are "absent"), which is what a good unanswerable question asks about.

With catalogs=N, N catalog pages repeat fact sentences of the sheets (CATALOG_FACTS each): half
word for word (another passage that answers the same, an alternative), half with another value
(the documents contradict each other, a conflict). Each copy is a fact too, with "copy_of".

With people=N, N made-up engineers design the products, a few each, and each gets a page
(tools/benchmarks/b1_people.py): the planted multi-hop questions. people=0 and catalogs=0 give
the corpus of 0.16.2 exactly: the designers are drawn the same way, then replaced.
"""

import random
import re

from b1_people import add_people_pages, assign_designers

BRANDS = ["Corvel", "Nimbra", "Taskon", "Velura", "Ostrik", "Pemba", "Quirro", "Halvex",
          "Lumato", "Drevin", "Sarkel", "Ombria", "Fennick", "Yaltro", "Brisca", "Mordane",
          "Tevari", "Glaston", "Ruvio", "Kestrel", "Zandor", "Ilvana", "Parsec", "Wendro"]
KINDS = ["router", "kettle", "drone", "speaker", "scanner", "lamp", "heater", "projector",
         "printer", "camera"]
CITIES = ["Vellmoor", "Ostrava Nova", "Kirrin Bay", "Tamsfield", "Ludo Harbor", "Brenvik",
          "Saltmere", "Corrow", "Elbany", "Fendale"]
PEOPLE = ["Ida Marsh", "Tomas Reyl", "Nora Quill", "Felix Arden", "Maya Sorn", "Owen Pike",
          "Lena Voss", "Arto Kell", "Rina Holt", "Jonas Brie"]
MATERIALS = ["recycled aluminium", "walnut wood", "frosted glass", "matte ceramic",
             "carbon fibre", "brushed steel"]
COLORS = ["amber", "violet", "teal", "white", "red", "green"]
MODES = ["quiet", "safe", "eco", "standby", "cooling"]

ATTRIBUTES = {
    "warranty": ("numeric", "The {e} comes with a warranty of {n} months.", [24, 18, 30, 36]),
    "weight": ("numeric", "The {e} weighs {n} grams without its cable.", range(310, 990, 20)),
    "price": ("numeric", "The {e} costs {n} euros in every shop.", range(39, 400, 7)),
    "battery": ("numeric", "On a full charge the battery of the {e} lasts {n} hours.",
                range(3, 40)),
    "assembly": ("fact", "Every {e} is assembled in a factory in {v}.", CITIES),
    "designer": ("fact", "The {e} was designed by the engineer {v}.", PEOPLE),
    "case": ("fact", "The case of the {e} is made of {v}.", MATERIALS),
    "reset": ("procedural", "To reset the {e}, hold the power button for {n} seconds, then "
              "unplug the cable and wait until the {v} light blinks.", range(5, 16)),
    "overheat": ("conditional", "If the {e} gets too hot, it switches to {v} mode by itself.",
                 MODES),
    "refund": ("conditional", "If the {e} is returned within {n} days of purchase, the buyer "
               "gets the full price back.", [14, 21, 30, 45, 60]),
}
INTRO = "This sheet describes the {e}, one of the products sold by the company in 2026."
ABSENT_PER_SHEET = 2
CATALOG = "Catalog page {n}: short notes on several products."
CATALOG_FACTS = 8
COPIED = ("warranty", "weight", "price", "battery", "assembly", "designer", "case", "refund")


def product_names(count, rng):
    """`count` different made-up product names such as "Nimbra K4 kettle"."""
    names = set()
    while len(names) < count:
        code = f"{rng.choice('ABCDEFGHKLMPRSTVX')}{rng.randint(1, 9)}"
        names.add(f"{rng.choice(BRANDS)} {code} {rng.choice(KINDS)}")
    return sorted(names)


def render_fact(entity, attribute, rng, designer=None):
    """One fact sentence and the values a correct answer must contain (designer: who)."""
    kind, template, choices = ATTRIBUTES[attribute]
    number, value = rng.choice(list(choices)), None
    if attribute == "reset":
        number, value = rng.choice(list(choices)), rng.choice(COLORS)
    elif not isinstance(number, int):
        number, value = None, number
    if attribute == "designer" and designer:
        value = designer           # drawn above all the same, so the other facts do not change
    sentence = template.format(e=entity, n=number, v=value)
    values = [str(item) for item in (number, value) if item is not None]
    return kind, sentence, values


def render_sheet(entity, rng, designer=None):
    """The text of one product sheet and its facts (with offsets in that text)."""
    names = sorted(ATTRIBUTES)
    absent = set(rng.sample(names, ABSENT_PER_SHEET))
    present = [name for name in names if name not in absent]
    rng.shuffle(present)
    text, facts = INTRO.format(e=entity), []
    for position, attribute in enumerate(present):
        kind, sentence, values = render_fact(entity, attribute, rng, designer)
        text += "\n\n" if position == len(present) // 2 else " "
        facts.append({"entity": entity, "attribute": attribute, "kind": kind,
                      "values": values, "start": len(text), "end": len(text) + len(sentence)})
        text += sentence
    return text, facts, sorted(absent)


def build_corpus(count=120, seed=7, catalogs=0, people=0):
    """
    Render `count` product sheets; return (documents, truth).

    Args:
        count: how many product sheets to make.
        seed: the random seed; the same seed gives the same corpus.
        catalogs: how many catalog pages repeat facts of the sheets (0: none, the corpus of
            0.16.2 exactly).
        people: how many engineers design the products, each with a page (0: none).

    Returns:
        documents is {file name: text}; truth is {"facts": [...], "absent": {file: [...]},
        "entities": {file: product name}}, and with people also "people" {file: name} and
        "bridges" [{"product", "person", "sheet"}].
    """
    if not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a whole number of 1 or more, got {count!r}")
    rng = random.Random(seed)
    documents, truth = {}, {"facts": [], "absent": {}, "entities": {}}
    names = product_names(count, rng)
    designers = assign_designers(names, people, random.Random(f"{seed}:people")) if people \
        else {}
    for number, entity in enumerate(names, start=1):
        doc_id = f"sheet-{number:03d}.md"
        text, facts, absent = render_sheet(entity, rng, designers.get(entity))
        documents[doc_id] = text
        truth["facts"] += [dict(fact, doc_id=doc_id) for fact in facts]
        truth["absent"][doc_id], truth["entities"][doc_id] = absent, entity
    if catalogs:
        add_catalogs(documents, truth, catalogs, random.Random(f"{seed}:catalogs"))
    if people:
        add_people_pages(documents, truth, designers, random.Random(f"{seed}:pages"))
    return documents, truth


def add_catalogs(documents, truth, count, rng):
    """Add `count` catalog pages of copied facts, alternately the same and a changed value."""
    sources = [fact for fact in truth["facts"] if fact["attribute"] in COPIED]
    picked = rng.sample(sources, min(len(sources), count * CATALOG_FACTS))
    for page in range(count):
        doc_id, text = f"catalog-{page + 1:02d}.md", CATALOG.format(n=page + 1)
        for number, fact in enumerate(picked[page * CATALOG_FACTS:(page + 1) * CATALOG_FACTS]):
            sentence = documents[fact["doc_id"]][fact["start"]:fact["end"]]
            same = number % 2 == 0
            values = fact["values"] if same else [changed(fact, rng)]
            if not same:      # whole words only: the 4 of "K4" is part of the product's name
                sentence = re.sub(rf"(?<!\w){re.escape(fact['values'][0])}(?!\w)", values[0],
                                  sentence, count=1)
            text += " "
            truth["facts"].append({**fact, "doc_id": doc_id, "values": values, "same": same,
                                   "copy_of": f"{fact['doc_id']}:{fact['attribute']}",
                                   "start": len(text), "end": len(text) + len(sentence)})
            text += sentence
        documents[doc_id] = text


def changed(fact, rng):
    """Another value of the fact's attribute than the one it has."""
    _, _, choices = ATTRIBUTES[fact["attribute"]]
    others = [str(value) for value in choices if str(value) != fact["values"][0]]
    return rng.choice(others)
