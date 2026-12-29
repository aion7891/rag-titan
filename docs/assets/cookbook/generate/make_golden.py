"""Make a golden set from the documents in docs/: one model writes, another checks."""

from rag_titan.evaluation import generate_golden
from rag_titan.llm import OllamaLLM

result = generate_golden(
    files=["docs/"],                  # your documents
    size=12,                          # how many questions you want
    llm=OllamaLLM("gemma3:4b"),       # writes the questions
    verifier=OllamaLLM("qwen3:4b"),   # checks every one
)

first = result["questions"][0]
print("First question:", first["question"])
print("Answer:", first["expected_answer"])
print("Evidence:", first["expected_evidence"][0]["quote"])
