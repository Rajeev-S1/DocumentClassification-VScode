import copy
import unittest
from unittest.mock import patch

from PIL import Image

from app import engine
from app.config import DEFAULT_CONFIG
from app.segmentation import inherit_continuation_types, segment_pages


class ClassificationScoringTests(unittest.TestCase):
    def setUp(self):
        self.cfg = copy.deepcopy(DEFAULT_CONFIG)

    def test_invoice_heading_outweighs_po_number_column_and_references(self):
        text = (
            "Bioplex\nINVOICE\nwe love chemistry\n"
            "INVOICE # BPXINV-00550\nDATE: 23.05.2021\n"
            "P.O. NUMBER\nBPXPO-00536\nQUANTITY\nUNIT PRICE\nTOTAL"
        )

        scores, matched = engine.text_evidence(text, self.cfg)

        self.assertEqual(engine.document_title(text), "invoice")
        self.assertEqual(scores["invoice"], 0.8)
        self.assertEqual(scores["purchase_order"], 0)
        self.assertNotIn("po number", self.cfg["keywords"]["purchase_order"]["keywords"])
        self.assertNotIn("po no", self.cfg["keywords"]["purchase_order"]["keywords"])
        self.assertNotIn("purchase_order", [label for label, terms in matched.items() if terms])

    def test_po_number_field_does_not_count_as_purchase_order_title(self):
        scores, matched = engine.text_evidence(
            "P.O. NUMBER\nBPXPO-00536\nSupplier\nOrder Date\nUnit Price",
            self.cfg,
        )

        self.assertIsNone(engine.document_title("P.O. NUMBER\nBPXPO-00536"))
        self.assertEqual(scores["purchase_order"], 0)
        self.assertEqual(matched["purchase_order"], {})

    def test_purchase_order_title_and_po_hash_title_receive_boost(self):
        expected_scores = {"PURCHASE ORDER": 0.9, "PO # BPXPO-00536": 0.4}
        for title, expected_score in expected_scores.items():
            with self.subTest(title=title):
                scores, matched = engine.text_evidence(title, self.cfg)
                self.assertEqual(engine.document_title(title), "purchase_order")
                self.assertEqual(scores["purchase_order"], expected_score)
                self.assertEqual(matched["purchase_order"]["document title"], 4)

    def test_title_beyond_first_eight_lines_does_not_receive_title_boost(self):
        text = "Company information\n" * 8 + "INVOICE\nInvoice Number: INV-10001"

        scores, matched = engine.text_evidence(text, self.cfg)

        self.assertIsNone(engine.document_title(text))
        self.assertNotIn("document title", matched["invoice"])
        self.assertEqual(scores["purchase_order"], 0)

    def test_strong_image_prediction_overrides_weak_text_without_review(self):
        image_scores = {"invoice": 0.91, "purchase_order": 0.2}
        with (
            patch("app.engine.run_ocr", return_value=("unrecognized text with random words", [])),
            patch("app.engine.ink_ratio", return_value=0.2),
            patch.object(engine.IMAGE, "state", "ready"),
            patch.object(engine.IMAGE, "predict", return_value=image_scores),
        ):
            result = engine.classify_page(Image.new("RGB", (100, 100), "white"), self.cfg)

        self.assertEqual(result["label"], "invoice")
        self.assertNotEqual(result["status"], "REVIEW REQUIRED")

    def test_weak_titleless_table_page_inherits_previous_type_and_group(self):
        results = [
            {
                "label": "invoice",
                "status": "HIGH EVIDENCE",
                "ocr_text": "INVOICE\nInvoice Number: INV-10001\nDescription Quantity Unit Price Amount",
                "ocr_scores": {"invoice": 0.8},
            },
            {
                "label": "UNKNOWN",
                "status": "LOW EVIDENCE",
                "ocr_text": "Description Quantity Unit Price Amount\nWidget 2 5 10",
                "ocr_scores": {"invoice": 0.2},
            },
        ]

        inherit_continuation_types(results)

        self.assertEqual([result["label"] for result in results], ["invoice", "invoice"])
        self.assertTrue(results[1]["continuation_inherited"])
        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_po_reference_does_not_block_invoice_continuation_inheritance(self):
        results = [
            {
                "label": "invoice",
                "status": "HIGH EVIDENCE",
                "ocr_text": "INVOICE\nInvoice Number: INV-10001\nDescription Quantity Unit Price Amount",
                "ocr_scores": {"invoice": 0.8},
            },
            {
                "label": "purchase_order",
                "status": "LOW EVIDENCE",
                "ocr_text": "P.O. NUMBER\nBPXPO-00537\nDescription Quantity Unit Price Amount",
                "ocr_scores": {"purchase_order": 0.3},
            },
        ]

        inherit_continuation_types(results)

        self.assertEqual([result["label"] for result in results], ["invoice", "invoice"])
        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_same_type_continuation_without_repeated_title_stays_one_document(self):
        results = [
            {
                "label": "invoice",
                "status": "HIGH EVIDENCE",
                "ocr_text": "INVOICE\nInvoice Number: INV-10001\nDescription Quantity Unit Price Amount\nItem 1",
            },
            {
                "label": "invoice",
                "status": "HIGH EVIDENCE",
                "ocr_text": "Item 2\nSubtotal\nSales Tax\nTotal Due",
            },
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])


if __name__ == "__main__":
    unittest.main()
