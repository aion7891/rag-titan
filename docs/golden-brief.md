# Write a brief

A **brief** is a short file that says what you want your golden set to test: who asks,
what matters most, what to leave out. The question writer reads it when it
[generates questions](golden-generation.md), and the [golden judge](golden-judge.md) uses it to
check that each question fits. Without a brief, both work as before.

```text
golden-brief.md ──► rag-titan golden --size 50 --brief ...         the writer follows it
                └─► rag-titan golden judge ... --brief ...         the judge checks "fits_brief"
```

A brief steers the questions. It never switches off a check: a question that breaks a rule is
dropped whatever the brief says.

## Write one in two commands

```bash
rag-titan golden brief --files docs/     # writes golden-brief.md, your headings under Focus
# edit golden-brief.md, then:
rag-titan golden --files docs/ --size 50 --brief golden-brief.md
```

`rag-titan golden brief` writes the default brief. With `--files`, it lists your documents'
headings under **Focus**, so you can delete the ones you don't care about. Other options:
`--show` prints the brief instead of writing it, a file name writes somewhere else, and
`--force` replaces a file that already exists.

This is the default brief:

```markdown
# Golden set brief
<!-- Tell rag-titan what you want to test. Only what you change is used. -->

## Purpose
Check that the assistant answers questions about these documents correctly, from the documents only.

## Who asks
People who use these documents but have not read them closely.

## Focus
<!-- the topics you care about most, one per line: most questions come from them.
     A heading covers everything under it. Delete the ones you do not care about. -->
## Skip
<!-- documents or headings no question should come from, one per line -->

## How they ask
Short, everyday questions. Some typed quickly, some as search keywords.

## Answers should
Be short, use the documents' words, and include numbers with their unit.

## Risks
<!-- mistakes that would hurt most if the assistant made them -->
Wrong numbers, deadlines and amounts.

## Out of scope
<!-- things people ask that these documents do not answer, one per line -->
```

**Only what you change is used.** rag-titan compares each section with the default text, so
the default brief, or a section you leave alone, changes nothing: the prompts and the
cache stay exactly as without a brief.

## What each section does

| Section | What it does | Applied by |
|---|---|---|
| Purpose | what the questions are for | the writer's prompt |
| Who asks | the people asking: new staff, customers, experts | the writer's prompt, also for rewordings and near misses |
| How they ask | their wording: short, formal, keywords, typos | the writer's prompt, also for rewordings and near misses |
| Answers should | how an expected answer looks | the writer's prompt |
| Risks | the mistakes that would hurt most | the writer's prompt |
| **Focus** | the topics you care about: 60% of the single-passage questions come from them | **code** |
| **Skip** | documents or headings no question may come from (the checks still read them) | **code** |
| **Out of scope** | what people ask that the documents don't answer: up to half of the unanswerable questions ask about these topics | the writer, checked by code |

Focus and Skip are applied by **code**, so the same brief always picks the same passages. An
item matches a passage when it names:

- **the document:** `archive/*.md`, `old-policy.pdf`;
- **a heading the passage sits under or holds:** `Appendix` matches `## Appendix: archived 2024 rules`;
- **for Focus only, words:** every meaningful word of the item is in the passage
  (`expense claims` matches "To claim your expenses ...").

Headings are Markdown `#` lines; other files match by name and words. If a Focus item
matches no passage, the run stops and says so, before any model call.

A brief must stay under 600 words: it guides the questions, it is not a second document.
Text outside the sections is kept as **notes** for the writer.

## An example

A brief for an employee handbook, where new staff ask about leave and expenses:

```markdown
## Who asks
New employees in their first month.

## Focus
Annual leave
Expense claims

## Skip
archive/*.md
Appendix

## Risks
Wrong deadlines and amounts of money.

## Out of scope
Salaries and bonuses
Pension plans
```

The generator's summary then says what the brief did, for example
`brief 3f9c21ab: 30 from Focus · 12 passages skipped · 3 out-of-scope questions`.

## The brief and the judge

Give the judge the same brief: `rag-titan golden judge golden.json --files docs/ --brief
golden-brief.md`. It checks **fits_brief** for every record:

- a record whose evidence sits under **Skip** fails, by code, with no model;
- when the brief changes the writer's sections (Purpose, Who asks, ...), both judges read
  them and say whether the question fits;
- with no brief, or a brief that changes only Focus, Skip and Out of scope, the models are
  not asked about it.

The verdict keeps the brief's hash. Changing the brief makes every verdict old, and the next
run judges the records again.

## In Python

```python
from rag_titan.evaluation import generate_golden, judge_golden

generate_golden(files=["docs/"], size=50, brief="golden-brief.md")
judge_golden("golden.json", files=["docs/"], brief="golden-brief.md")
```

`brief` takes a file path, or the brief as text with `Who asks: ...` labels
(`brief="Who asks: new employees. Skip: Appendix"`).
