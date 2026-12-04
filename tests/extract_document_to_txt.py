"""Extract OCR text from one supported document into a page-ordered TXT file."""
import argparse
import getpass
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

from app import config, convert, engine

DOCUMENT_FILEPATH = r"D:\Doc_classifier_app\docapp\thermal-print.pdf"
OUTPUT_TXT_FILEPATH = r"D:\Doc_classifier_app\docapp\result.txt"


def _document_path(value):
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    kind = convert.kind_of(path.name)
    if kind is None:
        raise ValueError(f"Unsupported file type. Accepted: {convert.ACCEPT_TEXT}.")
    if not convert.signature_ok(path, path.suffix):
        raise ValueError("The file contents do not match its file extension.")
    return path, kind


def _pdf_path(source, kind, temporary_dir):
    if convert.needs_password(source, kind):
        unlocked = Path(temporary_dir) / f"unlocked{source.suffix.lower()}"
        for attempt in range(1, 4):
            password = getpass.getpass(f"Password (attempt {attempt} of 3): ")
            if convert.unlock(source, kind, password, unlocked):
                source = unlocked
                break
            print("Incorrect password.", file=sys.stderr)
        else:
            raise convert.ConvertError("The document could not be unlocked after 3 attempts.")

    return convert.to_pdf(source, kind, Path(temporary_dir) / "converted.pdf")[0]


def _extract_pages(pdf_path, cfg):
    document = pymupdf.open(pdf_path)
    try:
        extracted = []
        for page_number, page in enumerate(document, start=1):
            image = engine.render_page(page, cfg["ocr"]["render_zoom"])
            result = engine.classify_page(image, cfg)
            extracted.append(f"===== Page {page_number} =====\n{result['ocr_text']}")
        return extracted
    finally:
        document.close()


def _write_without_overwrite(source, output, text):
    if output:
        destination = Path(output).expanduser()
        if destination.suffix.lower() != ".txt":
            raise ValueError("The output file must have a .txt extension.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8", newline="\n") as file:
            file.write(text)
        return destination

    base = source.with_name(f"{source.stem}_extracted")
    suffix = 1
    while True:
        destination = base.with_name(f"{base.name}_{suffix}.txt")
        try:
            with destination.open("x", encoding="utf-8", newline="\n") as file:
                file.write(text)
            return destination
        except FileExistsError:
            suffix += 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract OCR text from one PDF, image, or DOCX using the app's existing OCR pipeline."
    )
    parser.add_argument(
        "document",
        nargs="?",
        default=DOCUMENT_FILEPATH,
        help="input file path (defaults to DOCUMENT_FILEPATH in this script)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=OUTPUT_TXT_FILEPATH,
        help="optional .txt output path; existing files are never overwritten",
    )
    args = parser.parse_args(argv)

    try:
        source, kind = _document_path(args.document)
        with tempfile.TemporaryDirectory(prefix="docapp-text-extract-") as temporary_dir:
            pdf_path = _pdf_path(source, kind, temporary_dir)
            pages = _extract_pages(pdf_path, config.load())
        destination = _write_without_overwrite(source, args.output, "\n\n".join(pages) + "\n")
    except (OSError, ValueError, convert.ConvertError) as error:
        print(f"Extraction failed: {error}", file=sys.stderr)
        return 1

    print(f"Extracted {len(pages)} page(s) to: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
