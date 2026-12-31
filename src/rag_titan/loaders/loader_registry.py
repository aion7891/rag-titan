"""
Picks the right loader for a file based on its extension.
Add new loaders to the LOADERS list.
"""

import os
from pathlib import Path

from rag_titan.loaders.docx_loader import DocxLoader
from rag_titan.loaders.pdf_loader import PdfLoader
from rag_titan.loaders.text_loader import TextLoader

LOADERS = [
    PdfLoader(),
    DocxLoader(),
    TextLoader(),
]


def get_loader(path):
    """
    Find the loader that can read this file.

    Raises:
        ValueError: when no loader supports the file extension.
    """
    extension = os.path.splitext(str(path))[1].lower()

    for loader in LOADERS:
        if extension in loader.extensions:
            return loader

    supported = [ext for loader in LOADERS for ext in loader.extensions]
    raise ValueError(f"Unsupported file type '{extension}'. Supported: {supported}")


def supported_files(folder):
    """
    Every file under a folder that a loader reads, in a fixed order. Files and folders whose
    names start with "." are left out.

    Args:
        folder: the folder to read.
    """
    folder = Path(folder)
    extensions = {extension for loader in LOADERS for extension in loader.extensions}
    return sorted(item for item in folder.rglob("*") if item.is_file()
                  and item.suffix.lower() in extensions
                  and not any(part.startswith(".") for part in item.relative_to(folder).parts))


def load_document(path):
    """Load any supported file and return its document dict."""
    return get_loader(path).load(path)
