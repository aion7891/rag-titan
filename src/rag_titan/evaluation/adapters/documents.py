"""
The documents an evaluation needs: from files, a dict, or a function.

    DocumentSource(files=["docs/"])                    # every PDF, DOCX, MD, TXT in the folder
    DocumentSource(documents={"hr.md": text})
    DocumentSource(documents=fetch_text)               # doc_id -> text, for big collections

The documents are what gold evidence and retrieved text are placed in. With a function only
the documents that matter are fetched: those holding gold evidence and those your RAG named
in a "doc_id". A collection of millions of documents is never loaded.
"""

from pathlib import Path

from rag_titan.evaluation.metrics import parse_evidence_id
from rag_titan.loaders.loader_registry import LOADERS, load_document

SUPPORTED = {extension for loader in LOADERS for extension in loader.extensions}


class DocumentSource:
    """
    Where the documents of an evaluation come from.

    Args:
        files: file or folder paths; a document's id is its file name ("hr.md").
        documents: {doc_id: text}, or a function doc_id -> text.
    """

    def __init__(self, files=None, documents=None):
        if files is not None and documents is not None:
            raise ValueError("Give files or documents, not both")
        self.function = documents if callable(documents) else None
        self.texts = {}
        if files is not None:
            self.texts = _load_files(files)
        elif isinstance(documents, dict):
            self.texts = _checked(documents)
        elif documents is not None and self.function is None:
            raise ValueError("documents must be a dict {doc_id: text} or a function "
                             "doc_id -> text")

    def documents_for(self, doc_ids):
        """Return {doc_id: text}: every loaded document, or with a function the ones asked for."""
        if self.function is None:
            return dict(self.texts)
        fetched = {}
        for doc_id in sorted(doc_ids):
            text = self.function(doc_id)
            if not isinstance(text, str):
                raise ValueError(f"The documents function returned {type(text).__name__} "
                                 f"for {doc_id!r}; it must return the document's text")
            fetched[doc_id] = text
        return fetched


def needed_documents(golden, chunks, lazy):
    """
    Return the ids of the documents an evaluation needs.

    Args:
        golden: the golden questions.
        chunks: the chunks the RAG returned ({"doc_id"} may be None).
        lazy: True when documents come from a function: evidence must then name its document.
    """
    needed = {chunk["doc_id"] for chunk in chunks if chunk.get("doc_id")}
    for record in golden:
        for evidence in record.get("expected_evidence") or []:
            if isinstance(evidence, dict) and evidence.get("doc_id"):
                needed.add(evidence["doc_id"])
            elif lazy:
                raise ValueError(f"Question {record['id']!r}: with documents given as a "
                                 "function, evidence must name its document: "
                                 '{"doc_id", "start", "end", "quote"}')
        for label in record.get("required_evidence_ids") or []:
            needed.add(parse_evidence_id(label)[0])
    return needed


def _load_files(files):
    """Load every file (folders: every supported file in them) as {file name: text}."""
    if isinstance(files, (str, Path)):
        files = [files]
    texts = {}
    for path in _expand(files):
        document = load_document(path)
        if document["source"] in texts:
            raise ValueError(f"Two files are called {document['source']!r}: rename one, "
                             "a document's id is its file name")
        if document["text"].strip():
            texts[document["source"]] = document["text"]
    if not texts:
        raise ValueError("No document with text was found in the files")
    return texts


def expand_files(files):
    """The file paths (as texts) of files and folders: every supported file of a folder."""
    return [str(path) for path in _expand([files] if isinstance(files, (str, Path)) else files)]


def _expand(files):
    """The file paths, with every folder replaced by its supported files, in a fixed order."""
    paths = []
    for value in files:
        path = Path(value)
        if path.is_dir():
            paths += sorted(item for item in path.rglob("*") if item.is_file()
                            and item.suffix.lower() in SUPPORTED
                            and not any(part.startswith(".")
                                        for part in item.relative_to(path).parts))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"File not found: {path}")
    return paths


def _checked(documents):
    """Return the documents dict after checking every text."""
    for doc_id, text in documents.items():
        if not isinstance(text, str):
            raise ValueError(f"Document {doc_id!r} must be a text, got {type(text).__name__}")
    return dict(documents)
