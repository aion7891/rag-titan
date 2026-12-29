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

## An example: how a brief shapes the golden set

Take the three policies of [recipe 8](cookbook/generate-golden.md): laptops and phones, leave,
travel. Say your assistant is for **new employees**, leave matters most, and the laptop policy
belongs to another team, so you want no questions about it:

```markdown
## Who asks
New employees in their first month.

## Focus
Leave and holidays

## Skip
equipment.md

## Risks
Wrong deadlines and amounts of money.

## Out of scope
Salaries and bonuses
Working from home
```

```bash
rag-titan golden --files docs/ --size 20 --brief golden-brief.md
```

![A brief on recipe 8's three policies: code skips equipment.md and takes most questions from leave.md; the writer's prompt gets who asks and the risks; some unanswerable questions ask about salaries and working from home; the usual checks run and golden.json comes out](assets/images/brief-flow.svg)

The image is drawn from the real brief code run on these three documents. Here is what each
part does:

1. **Code picks the passages.** No question comes from `equipment.md`, which matches Skip.
   60% of the single-passage questions come from `leave.md`, whose heading matches Focus, and
   the rest from `travel.md`. The checks still read every document: a leave answer that the
   laptop policy contradicts is still caught.
2. **The writer's prompt gets two lines:** who asks and the risks. The writer then leans
   toward what a newcomer asks, and toward deadlines and money, wherever the facts allow.
3. **Code plans the unanswerable questions.** Without a brief, they are near misses: a real
   question changed so that the documents no longer answer it. With Out of scope, up to half
   ask what people really ask but the documents don't cover. A model writes them, and the
   usual checks drop any that a passage answers after all.
4. **The same checks as always** decide what is written. A brief changes what is asked; it
   never lets a bad question through.

## Run it: generate with the brief, then judge the set

The [download of recipe 8](assets/cookbook/generate/policies.zip) holds this brief
(`golden-brief.md`) and the script below. Both terminals replay a **real run** (gemma3:4b
writes, qwen3:4b checks, then gemma4:latest and gemma3:4b judge), so every line is real output.

=== "Command line"

    ![The brief is shown; rag-titan golden writes 7 questions with it, none from equipment.md; rag-titan golden judge checks them with the same brief](assets/images/eval-terminal/brief-cli.svg)

    ```bash
    export LLM_PROVIDER=ollama LLM_MODEL=gemma3:4b
    rag-titan golden --files docs/ --size 12 --verifier-model qwen3:4b --brief golden-brief.md
    rag-titan golden judge golden.json --files docs/ --brief golden-brief.md
    ```

=== "Python"

    ![A script calls generate_golden with the brief, prints the first questions, then judge_golden with the same brief and prints the verdicts](assets/images/eval-terminal/brief-python.svg)

    ```python
    from rag_titan.evaluation import generate_golden, judge_golden
    from rag_titan.llm import OllamaLLM

    made = generate_golden(
        files=["docs/"], size=12, brief="golden-brief.md",   # the brief steers the questions
        llm=OllamaLLM("gemma3:4b"),                          # writes them
        verifier=OllamaLLM("qwen3:4b"),                      # checks every one
        show=False,
    )
    judged = judge_golden(
        "golden.json", files=["docs/"], brief="golden-brief.md",   # the same brief
        judge=OllamaLLM("gemma4:latest"),                         # judge A
        reviewer=OllamaLLM("gemma3:4b"),                          # judge B, blind
        show=False,
    )
    print("Judge:", judged["summary"]["status"])
    ```

The generator's summary says what the brief did:

```text
  brief b563f632: 2 from Focus · 1 passages skipped · 1 out-of-scope questions
```

Here is what changed, against [recipe 8's run](cookbook/generate-golden.md) of the same
documents and models without a brief:

| | Without a brief | With this brief |
|---|---|---|
| Answerable questions, by document | laptops 2, leave 3, travel 2 | laptops 0, leave 2, travel 4 |
| A question | "How many hours do you have to report a lost laptop?" | "What is the total amount of compensated time off granted annually to staff members working standard hours?" |
| The unanswerable one | "How many hours do you have to report a lost tablet?" (a near miss) | "How often are performance bonuses typically awarded to team leads?" (Out of scope: salaries and bonuses) |
| The judge | pass 5 · fix 3 | pass 2 · fix 4 · unsure 1 |

- **Skip worked fully:** no question comes from the laptop policy.
- **Out of scope worked:** the unanswerable question asks about bonuses, which new employees
  really ask. Code passes its fits_brief check, because the brief asked for it.
- **Focus decides where questions are tried, not what survives.** 60% of the one-passage
  attempts started in the leave policy, but the checks dropped more of them ("no unused fact" in a short page),
  so travel ended with more. On longer documents, Focus shows more.
- **The judge was stricter with this set.** Two travel answers leave out the finance office's
  approval for trips abroad (real), and "total amount compensated time off" doesn't say
  full-time or part-time (fair). One travel question was called off-brief because "the brief
  focuses on deadlines and money": small judges still read Risks too narrowly at times.

## The brief and the judge

Give the judge the same brief: `rag-titan golden judge golden.json --files docs/ --brief
golden-brief.md`. It checks **fits_brief** for every record:

- a record whose evidence sits under **Skip** fails, by code, with no model;
- an unanswerable question written for one of the brief's **Out of scope** topics passes, by
  code;
- when the brief changes the writer's sections (Purpose, Who asks, ...), both judges read
  them and say whether the question fits. They are told that Risks names the mistakes that
  hurt most, not the only topics allowed: "off" means the people of Who asks wouldn't ask it,
  or it goes against the Purpose;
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
