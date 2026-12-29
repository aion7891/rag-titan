"""
evaluate_any(): run any RAG system on a golden set and score every stage it shows.

    from rag_titan.evaluation import evaluate_any

    report = evaluate_any(my_rag, "golden.json", files=["docs/"])         # your own RAG
    report = evaluate_any(RAGTitan("simple"), "golden.json", files=files)  # a rag-titan pipeline

The report is the RAGEvaluator report plus its "analysis" (error ranges, failure codes, the
funnel, slices, the weakest areas). A rag-titan pipeline is scored on every stage, embeddings
included. Another system is scored on what it returns (see adapters/base.py). Its chunking is
scored when its adapter gives its chunks of the gold documents (see own_chunks.py); the chunks
it returned for its questions alone cannot show that, so otherwise that stage is left out.
"""

from rag_titan.evaluation.adapters.base import as_adapter
from rag_titan.evaluation.adapters.documents import DocumentSource, needed_documents
from rag_titan.evaluation.adapters.own_chunks import (
    chunking_stage,
    gold_documents,
    match_ids,
    own_chunks,
)
from rag_titan.evaluation.adapters.placement import place_texts, stand_in_gold
from rag_titan.evaluation.adapters.run import run_golden
from rag_titan.evaluation.analysis import analyze
from rag_titan.evaluation.collect import collect_dataset
from rag_titan.evaluation.dataset import check_reviewed, join_runs
from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.rag_evaluator import RAGEvaluator
from rag_titan.evaluation.reports.manager import ReportManager
from rag_titan.evaluation.reports.run import add_baseline


def evaluate_any(rag, golden, files=None, documents=None, k=5, workers=1,
                 require_validated=False, baseline=None, show=True):
    """
    Run a RAG system on a golden set and score every stage it exposes.

    Args:
        rag: a RAGTitan, a RagAdapter, or a function question -> answer text or dict.
        golden: path to a golden set, or a list of golden questions.
        files: file or folder paths of the source documents (a document's id is its file
            name). A RAGTitan pipeline indexes these.
        documents: instead of files: {doc_id: text}, or a function doc_id -> text that is
            asked only for the documents that matter.
        k: how many retrieved results are scored per question.
        workers: questions asked at the same time (threads), for slow models or services.
        require_validated: True refuses golden questions no person has checked; "batch"
            also accepts audited batches, "judged" questions the golden judge passed, and
            "auto" questions the generator accepted (see trust.py). By default all are used,
            and the report says how many were checked.
        baseline: an earlier report (path or dict): what got worse beyond noise is listed.
        show: print the summary.

    Returns:
        The report, with "analysis", and "errors" ([{"id", "error"}]) for the questions where
        the system raised, and "warnings" for returned text that could not be placed.
    """
    records = check_reviewed(load_golden(golden), require_validated)
    if _is_titan(rag):
        report, data, complete = _titan_report(rag, records, files, documents, k)
    else:
        report, data, complete = _outside_report(rag, records, files, documents, k, workers)
    report["analysis"] = analyze(report, data, records, k=k, complete_chunks=complete)
    if baseline is not None:
        manager = ReportManager()
        previous = baseline if isinstance(baseline, dict) else manager.load_json(baseline)
        add_baseline(report, manager.compare_with_baseline(report, previous))
    if show:
        print(shown_text(report))
    return report


def _is_titan(rag):
    """True for a RAGTitan (imported here: rag_titan.app imports this package)."""
    from rag_titan.app import RAGTitan
    return isinstance(rag, RAGTitan)


def _titan_report(rag, records, files, documents, k):
    """Index the files, ask every question, score every stage, embeddings included."""
    if documents is not None or not files:
        raise ValueError("A RAGTitan pipeline needs files=: the documents to index")
    files = [str(files)] if not isinstance(files, (list, tuple)) else [str(f) for f in files]
    data = collect_dataset(rag, files, records, include_embeddings=True)
    report = RAGEvaluator(k=k).evaluate(**data)
    report["errors"], report["warnings"] = [], []
    return report, data, True


def _outside_report(rag, records, files, documents, k, workers):
    """Ask every question, place what came back in the documents, and score it."""
    adapter = as_adapter(rag)
    asked = run_golden(adapter, records, workers)
    source = DocumentSource(files, documents)
    chunks = asked["registry"].chunk_list()
    texts = source.documents_for(needed_documents(records, chunks, source.function is not None))
    placed, warnings = place_texts(chunks, texts)
    gold = gold_documents(records, texts) if texts else set()
    own, own_warnings = own_chunks(adapter, gold, texts)
    if own:
        matched = match_ids(asked["runs"], chunks, own)
        own_ids = {chunk["id"] for chunk in own}
        placed = own + [c for c in placed if c["id"] not in matched and c["id"] not in own_ids]
    placed += stand_in_gold(records, placed, texts) if texts else []
    if not texts and any(record.get("expected_evidence") for record in records):
        warnings.append("no documents were given: evidence quotes cannot be placed, so "
                        "retrieval and context are scored only against expected_chunk_ids")

    report, data = _score(asked["runs"], records, placed, texts, k)
    if own:
        report = _with_chunking(report, chunking_stage(own, records, texts, gold), k)
    report["errors"], report["warnings"] = asked["errors"], warnings + own_warnings
    return report, data, bool(own)


def _score(runs, records, placed, texts, k):
    """Join the runs with the golden questions and evaluate them, without the chunking stage."""
    queries = join_runs(runs, records, placed, texts)
    if not texts:
        queries = [{key: value for key, value in query.items() if key != "expected_evidence"}
                   for query in queries]
    data = {"chunks": placed or None, "queries": queries}
    if texts:
        data["documents"] = texts
    evaluator = RAGEvaluator(k=k)
    return _without_chunking(evaluator, evaluator.evaluate(**data)), data


def _with_chunking(report, stage, k):
    """Put the chunking stage of the system's own chunks first, and score the report again."""
    evaluator = RAGEvaluator(k=k)
    report = {"chunking": stage, **report}
    report["root_causes"] = evaluator.analyzer.evaluate(report)
    report["scorecard"] = evaluator.scorer.evaluate(report)
    return report


def _without_chunking(evaluator, report):
    """Drop the chunking stage (the returned chunks are not the whole index) and rescore."""
    if report.pop("chunking", None) is not None:
        report["root_causes"] = evaluator.analyzer.evaluate(report)
        report["scorecard"] = evaluator.scorer.evaluate(report)
    return report


def shown_text(report):
    """The summary, then the questions where the system raised and the placement warnings."""
    lines = [report["analysis"]["summary"]]
    if report["errors"]:
        lines += ["", f"{len(report['errors'])} questions raised an error in your RAG:"]
        lines += [f"  {item['id']}: {item['error']}" for item in report["errors"][:5]]
    if report["warnings"]:
        lines += ["", f"{len(report['warnings'])} returned passages could not be placed "
                      "(see report['warnings']), first: " + report["warnings"][0]]
    return "\n".join(lines)
