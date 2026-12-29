"""Build the download of recipe 8: docs/assets/cookbook/generate/policies.zip.

It holds the three example policies, make_golden.py and the replies recorded in a real run
(as .rag_titan_eval/cache.sqlite), so a first run replays them in seconds, even without
Ollama. Delete .rag_titan_eval to ask the models yourself.

    python tools/cookbook/build_generate_kit.py           # write the zip
    python tools/cookbook/build_generate_kit.py --check   # fail if it is out of date
"""

import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "docs" / "assets" / "cookbook" / "generate"
OUTPUT = KIT / "policies.zip"
DATE = (2026, 12, 27, 0, 0, 0)   # fixed, so the same files always give the same zip


def kit_files():
    """Return {name in the zip: bytes} of everything the download holds."""
    files = {f"docs/{path.name}": path.read_bytes()
             for path in sorted((KIT / "documents").glob("*.md"))}
    if len(files) != 3:
        raise ValueError(f"expected the 3 example policies in {KIT / 'documents'}")
    for name in ("make_golden.py", "make_golden_brief.py", "golden-brief.md"):
        files[name] = (KIT / name).read_bytes()
    files[".rag_titan_eval/cache.sqlite"] = (KIT / "recorded-replies.sqlite").read_bytes()
    return files


def bundle(files):
    """Make a zip with fixed dates and permissions, so it only changes when a file does.

    Args:
        files: {name in the zip: bytes}.
    """
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, content)
    return output.getvalue()


def main():
    """Write the zip, or with --check fail when the committed one is out of date."""
    data = bundle(kit_files())
    if "--check" in sys.argv:
        if not OUTPUT.exists() or OUTPUT.read_bytes() != data:
            sys.exit(f"{OUTPUT.name} is out of date. Run this script to rebuild it.")
        print(f"{OUTPUT.name} is up to date")
        return
    OUTPUT.write_bytes(data)
    print(f"wrote {OUTPUT.relative_to(ROOT)} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
