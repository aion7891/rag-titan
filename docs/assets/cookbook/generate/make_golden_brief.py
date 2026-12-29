"""Make a golden set that follows golden-brief.md, then let two other models judge it."""

from rag_titan.evaluation import generate_golden, judge_golden
from rag_titan.llm import OllamaLLM

made = generate_golden(
    files=["docs/"], size=12, brief="golden-brief.md",   # the brief steers the questions
    llm=OllamaLLM("gemma3:4b"),                          # writes them
    verifier=OllamaLLM("qwen3:4b"),                      # checks every one
    show=False,
)
used = made["quality"]["brief"]
print(f"Written: {len(made['questions'])} questions, {used['focus_questions']} from Focus, "
      f"{used['skipped_passages']} passage skipped")
for record in made["questions"][:3]:
    print("  -", record["question"])

judged = judge_golden(
    "golden.json", files=["docs/"], brief="golden-brief.md",   # the same brief
    judge=OllamaLLM("gemma4:latest"),                         # judge A
    reviewer=OllamaLLM("gemma3:4b"),                          # judge B, blind
    show=False,
)
print("Judge:", judged["summary"]["status"])
