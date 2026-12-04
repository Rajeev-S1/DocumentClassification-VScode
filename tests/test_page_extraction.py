import copy
import io
import unittest
from unittest.mock import patch

from PIL import Image

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

from app import engine
from app.config import DEFAULT_CONFIG
from app.pdf_output import build_documents


def _png_bytes(color="white"):
    image = Image.new("RGB", (240, 320), color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _insert_scanned_image(page):
    page.insert_image(page.rect, stream=_png_bytes())


class PageExtractionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = copy.deepcopy(DEFAULT_CONFIG)

    def test_digital_page_uses_pyMuPDF_without_ocr(self):
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "Digital invoice text with enough meaningful content for classification.")
        page.insert_text((72, 100), "Invoice number date supplier amount payable")

        with patch("app.engine.run_ocr", side_effect=AssertionError("OCR should not run")):
            result = engine.extract_page_text(page, self.cfg, Image.new("RGB", (100, 100), "white"))

        self.assertEqual(result["page_type"], "digital")
        self.assertEqual(result["extraction_method"], "pymupdf")
        self.assertIn("Digital invoice text", result["text"])
        self.assertFalse(result["ocr_attempted"])
        document.close()

    def test_digital_page_with_small_image_remains_digital(self):
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "Digital document text with enough words and meaningful content.")
        page.insert_text((72, 100), "Another useful line to ensure reliable text extraction.")
        page.insert_image(pymupdf.Rect(72, 120, 110, 158), stream=_png_bytes("blue"))

        detection = engine.detect_page_type(page)

        self.assertEqual(detection["page_type"], "digital")
        self.assertLess(detection["image_coverage"], engine.PAGE_DETECTION_THRESHOLDS["scanned_image_coverage"])
        document.close()

    def test_scanned_page_uses_existing_ocr_pipeline(self):
        document = pymupdf.open()
        page = document.new_page()
        _insert_scanned_image(page)
        recognized = "Scanned invoice with item descriptions and amount due."

        with patch("app.engine.run_ocr", return_value=(recognized, [{"text": recognized, "confidence": None}])) as run_ocr:
            result = engine.extract_page_text(page, self.cfg, Image.new("RGB", (100, 100), "white"))

        self.assertEqual(result["page_type"], "scanned")
        self.assertEqual(result["extraction_method"], "ppocrv6")
        self.assertEqual(result["text"], recognized)
        run_ocr.assert_called_once()
        document.close()

    def test_mixed_pdf_extracts_each_page_independently_in_order(self):
        document = pymupdf.open()
        digital = document.new_page()
        digital.insert_text((72, 72), "Digital page with enough words for text extraction.")
        digital.insert_text((72, 100), "The original order remains unchanged.")
        scanned = document.new_page()
        _insert_scanned_image(scanned)
        recognized = "Scanned page recognized by OCR in the second position."

        with patch("app.engine.run_ocr", return_value=(recognized, [{"text": recognized, "confidence": None}])) as run_ocr:
            results = [
                engine.extract_page_text(page, self.cfg, Image.new("RGB", (100, 100), "white"))
                for page in document
            ]

        self.assertEqual([result["page_type"] for result in results], ["digital", "scanned"])
        self.assertIn("Digital page", results[0]["text"])
        self.assertEqual(results[1]["text"], recognized)
        run_ocr.assert_called_once()
        document.close()

    def test_scanned_page_with_existing_text_layer_falls_back_when_ocr_is_short(self):
        document = pymupdf.open()
        page = document.new_page()
        _insert_scanned_image(page)
        embedded = "Existing OCR text layer contains a complete description and all relevant values."
        page.insert_text((72, 72), embedded)

        with patch("app.engine.run_ocr", return_value=("OCR", [])) as run_ocr:
            result = engine.extract_page_text(page, self.cfg, Image.new("RGB", (100, 100), "white"))

        self.assertEqual(result["page_type"], "scanned")
        self.assertEqual(result["extraction_method"], "ppocrv6+text-layer-fallback")
        self.assertIn(embedded, result["text"])
        run_ocr.assert_called_once()
        document.close()

    def test_sparse_and_empty_pages_use_ocr_fallback(self):
        document = pymupdf.open()
        sparse = document.new_page()
        sparse.insert_text((72, 72), "1")
        document.new_page()
        recognized = "OCR recovered text from a sparse page."

        with patch("app.engine.run_ocr", return_value=(recognized, [{"text": recognized, "confidence": None}])) as run_ocr:
            results = [
                engine.extract_page_text(page, self.cfg, Image.new("RGB", (100, 100), "white"))
                for page in document
            ]

        self.assertEqual([result["page_type"] for result in results], ["ambiguous", "ambiguous"])
        self.assertEqual([result["extraction_method"] for result in results], ["ppocrv6", "ppocrv6"])
        self.assertEqual([result["text"] for result in results], [recognized, recognized])
        self.assertEqual(run_ocr.call_count, 2)
        document.close()

    def test_detection_thresholds_can_be_overridden(self):
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "Meaningful digital text with enough words to pass classification.")

        default_result = engine.detect_page_type(page)
        stricter_result = engine.detect_page_type(page, min_text_chars=1000)

        self.assertEqual(default_result["page_type"], "digital")
        self.assertEqual(stricter_result["page_type"], "ambiguous")
        document.close()

    def test_classification_and_json_keep_detection_metadata(self):
        document = pymupdf.open()
        page = document.new_page()
        text = "Digital invoice text with enough meaningful content for classification."
        page.insert_text((72, 72), text)
        page.insert_text((72, 100), "Invoice number date supplier amount payable")
        image = Image.new("RGB", (100, 100), "white")
        extraction = engine.extract_page_text(page, self.cfg, image)

        with patch("app.engine.run_ocr", side_effect=AssertionError("digital text should be reused")):
            result = engine.classify_page(image, self.cfg, extraction=extraction)

        documents = build_documents([result], [], include_text=True)
        page_detail = documents[0]["page_details"][0]
        self.assertIn(text, result["ocr_text"])
        self.assertIn("Invoice number date supplier amount payable", result["ocr_text"])
        self.assertEqual(page_detail["page_type"], "digital")
        self.assertEqual(page_detail["extraction_method"], "pymupdf")
        self.assertIn("ocr_text", page_detail)
        document.close()


if __name__ == "__main__":
    unittest.main()
