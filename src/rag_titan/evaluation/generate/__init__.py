"""
Generate golden questions from your documents with a model, every label checked.

    from rag_titan.evaluation.generate import split_passages, make_plan

Evidence first: facts with exact quotes (checked by code), then a question written from those
facts only (checked by code), then verification by a second model.
"""

from rag_titan.evaluation.generate.audit import audit_golden
from rag_titan.evaluation.generate.checks import content_words, question_problems
from rag_titan.evaluation.generate.facts import extract_facts
from rag_titan.evaluation.generate.from_questions import golden_from_questions
from rag_titan.evaluation.generate.generate import generate_golden
from rag_titan.evaluation.generate.passages import split_passages
from rag_titan.evaluation.generate.plan import TYPE_MIX, make_plan, shares
from rag_titan.evaluation.generate.review import review_golden
from rag_titan.evaluation.generate.styles import STYLE_MIX
from rag_titan.evaluation.generate.writer import build_record, pick_facts, write_question

__all__ = ["STYLE_MIX", "TYPE_MIX", "audit_golden", "build_record", "content_words",
           "extract_facts", "generate_golden", "golden_from_questions", "make_plan", "pick_facts",
           "question_problems", "review_golden", "shares", "split_passages", "write_question"]
