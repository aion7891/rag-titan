"""
People pages for B1: the second hop of planted multi-hop questions.

    designers = assign_designers(entities, count=40, rng)    # {product: "Edda Tarn"}
    add_people_pages(documents, truth, designers, rng)

With people=N, the product sheets name N made-up engineers as designers (a few products each,
so the name is a rare term that links passages), and every designer gets a page about them:
where their studio is, what they studied, when they joined. A question such as "In which city
is the studio of the designer of the Nimbra K4 kettle?" then needs two documents: the sheet
names the designer, the page gives the city, and neither says both. truth["bridges"] lists the
true pairs (a catalog's copy of a designer sentence is one too), so code can score a multi-hop
record.
"""

FIRST = ["Ida", "Tomas", "Nora", "Felix", "Maya", "Owen", "Lena", "Arto", "Rina", "Jonas",
         "Edda", "Piet", "Sanne", "Iker", "Mira", "Teo", "Ulla", "Bram", "Kaia", "Lio"]
LAST = ["Marsh", "Reyl", "Quill", "Arden", "Sorn", "Pike", "Voss", "Kell", "Holt", "Brie",
        "Tarn", "Vell", "Orrin", "Dask", "Fenn", "Lune"]
STUDIO_CITIES = ["Vellmoor", "Kirrin Bay", "Tamsfield", "Brenvik", "Saltmere", "Corrow",
                 "Elbany", "Fendale", "Ludo Harbor", "Ostrava Nova"]
FIELDS = ["industrial design", "mechanical engineering", "electronics", "architecture",
          "materials science"]
INTRO = "This page introduces {p}, one of the engineers who design products for the company."
PERSON_FACTS = {
    "studio": ("fact", "{p} runs a small design studio in the town of {v}.", STUDIO_CITIES),
    "studied": ("fact", "{p} studied {v} at university before starting work.", FIELDS),
    "joined": ("numeric", "{p} joined the company in {v} as a junior engineer.",
               range(2004, 2023)),
}


def people_names(count, rng):
    """`count` different made-up names such as "Edda Tarn"."""
    if not 1 <= count <= len(FIRST) * len(LAST):
        raise ValueError(f"people must be from 1 to {len(FIRST) * len(LAST)}, got {count!r}")
    every = [f"{first} {last}" for first in FIRST for last in LAST]
    return sorted(rng.sample(every, count))


def assign_designers(entities, count, rng):
    """{product: designer}: the products shared out over `count` people, a few each."""
    names = people_names(count, rng)
    products = sorted(entities)
    rng.shuffle(products)
    return {product: names[number % len(names)] for number, product in enumerate(products)}


def add_people_pages(documents, truth, designers, rng):
    """
    Add one page per designer named on a sheet, its facts, and truth["bridges"].

    Args:
        documents: {file name: text} of the corpus (the pages are added to it).
        truth: the truth of build_corpus(); gets the page facts and "bridges".
        designers: {product: designer} that the sheets used.
        rng: the random generator of the pages.
    """
    named = sorted({fact["values"][0] for fact in truth["facts"]
                    if fact["attribute"] == "designer" and "copy_of" not in fact})
    truth["bridges"], truth["people"] = [], {}
    for number, person in enumerate(named, start=1):
        doc_id, text = f"people-{number:02d}.md", INTRO.format(p=person)
        for attribute, (kind, template, choices) in PERSON_FACTS.items():
            value = str(rng.choice(list(choices)))
            sentence = template.format(p=person, v=value)
            text += " "
            truth["facts"].append({"entity": person, "attribute": attribute, "kind": kind,
                                   "values": [value], "doc_id": doc_id, "start": len(text),
                                   "end": len(text) + len(sentence), "person": True})
            text += sentence
        documents[doc_id], truth["people"][doc_id] = text, person
    paged = set(truth["people"].values())
    for fact in truth["facts"]:         # a catalog's copy of a designer sentence links too
        if fact["attribute"] == "designer" and fact["values"][0] in paged:
            truth["bridges"].append({"product": fact["entity"], "person": fact["values"][0],
                                     "sheet": fact["doc_id"]})
    return documents, truth
