import copy
import unittest
from unittest.mock import patch

from PIL import Image

from app import engine
from app.config import DEFAULT_CONFIG
from app.categories import DOCUMENT_TITLES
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

    def test_invoice_number_field_alone_is_not_a_document_title(self):
        text = "Invoice No: INV-10001\nDate: 2026-01-01\nSupplier: Acme"

        scores, matched = engine.text_evidence(text, self.cfg)

        self.assertIsNone(engine.document_title(text))
        self.assertNotIn("invoice number", matched["invoice"])
        self.assertNotIn("invoice no", matched["invoice"])
        self.assertNotIn("document title", matched["invoice"])
        self.assertEqual(scores["invoice"], 0)

    def test_delivery_challan_number_field_alone_is_neutral(self):
        text = "Delivery Challan No: DC-2001\nDate: 2026-01-01"

        scores, matched = engine.text_evidence(text, self.cfg)

        self.assertIsNone(engine.document_title(text))
        self.assertEqual(scores["delivery_challan"], 0)
        self.assertEqual(matched["delivery_challan"], {})

    def test_purchase_order_title_and_po_hash_title_receive_boost(self):
        expected_scores = {"PURCHASE ORDER": 0.9, "PO # BPXPO-00536": 0.4}
        for title, expected_score in expected_scores.items():
            with self.subTest(title=title):
                scores, matched = engine.text_evidence(title, self.cfg)
                self.assertEqual(engine.document_title(title), "purchase_order")
                self.assertEqual(scores["purchase_order"], expected_score)
                self.assertEqual(matched["purchase_order"]["document title"], 4)

    def test_purchase_order_title_split_across_extracted_lines_is_recognized(self):
        text = (
            "Malabar Marine & Logistics Corp. PURCHASE\n"
            "Willingdon Island Harbour Road, Kochi 682003 | GSTIN:\n"
            "32AABCM6612P1Z9 ORDER\n"
            "PO Number: PO-MML-2026-4418\nSupplier: Cochin Shipyard"
        )

        scores, _ = engine.text_evidence(text, self.cfg)

        self.assertEqual(engine.document_title(text), "purchase_order")
        self.assertEqual(max(scores, key=scores.get), "purchase_order")

    def test_title_beyond_first_eight_lines_does_not_receive_title_boost(self):
        text = "Company information\n" * 8 + "INVOICE\nInvoice Number: INV-10001"

        scores, matched = engine.text_evidence(text, self.cfg)

        self.assertIsNone(engine.document_title(text))
        self.assertNotIn("document title", matched["invoice"])
        self.assertEqual(scores["purchase_order"], 0)

    def test_delivery_challan_title_beats_eway_reference_on_page_20(self):
        text = (
            "Acme Logistics  DELIVERY CHALLAN\n"
            "Challan No: DC-2001\n"
            "E-Way Bill No: EWB-7001\n"
            "Goods Dispatched Via: Carrier"
        )

        scores, matched = engine.text_evidence(text, self.cfg)

        self.assertEqual(engine.document_title(text), "delivery_challan")
        self.assertGreaterEqual(scores["delivery_challan"], 0.4)
        self.assertEqual(scores["eway_bill"], 0)
        self.assertIn("document title", matched["delivery_challan"])

    def test_delivery_challan_reference_does_not_create_image_conflict_review(self):
        text = (
            "Acme Logistics DELIVERY CHALLAN\n"
            "Challan No: DC-2001\n"
            "Received the above goods"
        )
        image_scores = {"eway_bill": 0.91, "delivery_challan": 0.03}
        with (
            patch("app.engine.run_ocr", return_value=(text, [])),
            patch("app.engine.ink_ratio", return_value=0.2),
            patch.object(engine.IMAGE, "state", "ready"),
            patch.object(engine.IMAGE, "predict", return_value=image_scores),
        ):
            result = engine.classify_page(Image.new("RGB", (100, 100), "white"), self.cfg)

        self.assertEqual(result["label"], "delivery_challan")
        self.assertNotEqual(result["status"], "REVIEW REQUIRED")

    def test_supported_titles_match_inside_first_eight_lines(self):
        examples = {
            "invoice": "Acme Ltd. INVOICE",
            "purchase_order": "ACME PURCHASE ORDER",
            "delivery_challan": "ACME DELIVERY NOTE",
            "eway_bill": "Transport E-WAY BILL",
            "quotation": "Acme QUOTATION",
            "bank_statement": "Acme STATEMENT OF ACCOUNT",
        }
        for expected, text in examples.items():
            with self.subTest(label=expected):
                self.assertEqual(engine.document_title(text), expected)
        self.assertEqual(engine.document_title("Lotus Logistics Privte LimitedINVOICE"), "invoice")

    def test_every_supported_type_gets_only_the_title_boost(self):
        cfg = copy.deepcopy(self.cfg)
        for entry in cfg["keywords"].values():
            entry["keywords"] = {}

        for label, phrases in DOCUMENT_TITLES.items():
            text = f"Company Name {phrases[0]}"
            with self.subTest(label=label):
                scores, _ = engine.text_evidence(text, cfg)
                self.assertEqual(scores[label], 0.4)
                self.assertTrue(all(score == 0 for other, score in scores.items() if other != label))

    def test_strong_receipt_text_evidence_overrides_invoice_image_without_review(self):
        text = "Thank You Visit Again\nPaid By: Cash"
        image_scores = {"invoice": 0.90, "receipt": 0.05, "BLANK_PAGE": 0.01}
        with (
            patch("app.engine.run_ocr", return_value=(text, [])),
            patch("app.engine.ink_ratio", return_value=0.2),
            patch.object(engine.IMAGE, "state", "ready"),
            patch.object(engine.IMAGE, "predict", return_value=image_scores),
        ):
            result = engine.classify_page(Image.new("RGB", (100, 100), "white"), self.cfg)

        self.assertEqual(result["label"], "receipt")
        self.assertEqual(result["status"], "HIGH EVIDENCE")
        self.assertGreaterEqual(result["evidence_score"], 0.90)

    def test_purchase_order_title_with_strong_text_outweighs_invoice_image(self):
        text = (
            "PURCHASE ORDER\nPO Number: PO-3001\nOrder Date: 2026-01-01\n"
            "Supplier: Acme\nDelivery Date: 2026-01-15\nOrdered Quantity: 10"
        )
        image_scores = {"invoice": 0.88, "purchase_order": 0.08, "BLANK_PAGE": 0.01}
        with (
            patch("app.engine.run_ocr", return_value=(text, [])),
            patch("app.engine.ink_ratio", return_value=0.2),
            patch.object(engine.IMAGE, "state", "ready"),
            patch.object(engine.IMAGE, "predict", return_value=image_scores),
        ):
            result = engine.classify_page(Image.new("RGB", (100, 100), "white"), self.cfg)

        self.assertEqual(result["label"], "purchase_order")
        self.assertEqual(result["status"], "HIGH EVIDENCE")
        self.assertGreaterEqual(result["evidence_score"], 0.90)

    def test_invoice_text_with_gstin_does_not_get_receipt_bonus(self):
        text = (
            "INVOICE\nInvoice No: INV-10001\nGSTIN: 22AAAAA0000A1Z5\n"
            "Total: 100.00\nPaid By: Cash"
        )
        scores, _ = engine.text_evidence(text, self.cfg)

        self.assertEqual(engine.document_title(text), "invoice")
        self.assertEqual(max(scores, key=scores.get), "invoice")
        self.assertLess(scores["receipt"], 0.90)

    def test_pages_9_to_15_keep_invoice_and_purchase_order_titles(self):
        invoice_pages = [
            "INVOICE\nInvoice Number: INV-9\nGSTIN: 22AAAAA0000A1Z5\nTotal: 100",
            "INVOICE\nInvoice Number: INV-10\nGSTIN: 22AAAAA0000A1Z5\nTotal: 100",
            "INVOICE\nInvoice Number: INV-11\nGSTIN: 22AAAAA0000A1Z5\nTotal: 100",
            "Lotus Logistics Privte LimitedINVOICE\nInvoice Number: INV-12\nTotal: 100",
        ]
        purchase_order_pages = [
            f"PURCHASE ORDER\nPO Number: PO-{page}\nOrder Date: 2026-01-01\nSupplier: Acme"
            for page in range(13, 16)
        ]

        for text in invoice_pages:
            with self.subTest(text=text):
                scores, _ = engine.text_evidence(text, self.cfg)
                self.assertEqual(max(scores, key=scores.get), "invoice")
        for text in purchase_order_pages:
            with self.subTest(text=text):
                scores, _ = engine.text_evidence(text, self.cfg)
                self.assertEqual(max(scores, key=scores.get), "purchase_order")

    def test_strong_blank_image_prediction_ignores_footer_page_number_and_x_noise(self):
        image_scores = {"BLANK_PAGE": 0.95, "invoice": 0.01}
        blank_page_text = (
            "Synthetic sample\nPage 35",
            "Synthetic sample\nPage 36",
            "Synthetic sample\nPage 37",
            "Synthetic sample\nPage 38",
            "Synthetic sample\nPage 39\nXXXX XXXX",
        )
        for noisy_text in blank_page_text:
            with self.subTest(text=noisy_text):
                with (
                    patch("app.engine.run_ocr", return_value=(noisy_text, [])),
                    patch("app.engine.ink_ratio", return_value=0.0),
                    patch.object(engine.IMAGE, "state", "ready"),
                    patch.object(engine.IMAGE, "predict", return_value=image_scores),
                ):
                    result = engine.classify_page(Image.new("RGB", (100, 100), "white"), self.cfg)
                self.assertEqual(result["label"], "BLANK_PAGE")

    def test_high_image_score_does_not_override_real_text_evidence(self):
        text = "Invoice\nInvoice Date: 2026-01-01\nInvoice No: INV-1"
        image_scores = {"receipt": 0.93, "invoice": 0.04}
        with (
            patch("app.engine.run_ocr", return_value=(text, [])),
            patch("app.engine.ink_ratio", return_value=0.2),
            patch.object(engine.IMAGE, "state", "ready"),
            patch.object(engine.IMAGE, "predict", return_value=image_scores),
        ):
            result = engine.classify_page(Image.new("RGB", (100, 100), "white"), self.cfg)

        self.assertEqual(result["label"], "invoice")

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
                "ocr_text": "INVOICE\nInvoice Number: INV-10001\nPage 1 of 2\n"
                "Description Quantity Unit Price Amount",
                "ocr_scores": {"invoice": 0.8},
            },
            {
                "label": "UNKNOWN",
                "status": "LOW EVIDENCE",
                "ocr_text": "Page 2 of 2\nDescription Quantity Unit Price Amount\nWidget 2 5 10",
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
                "ocr_text": "INVOICE\nInvoice Number: INV-10001\nPage 1 of 2\n"
                "Description Quantity Unit Price Amount",
                "ocr_scores": {"invoice": 0.8},
            },
            {
                "label": "purchase_order",
                "status": "LOW EVIDENCE",
                "ocr_text": "Page 2 of 2\nP.O. NUMBER\nBPXPO-00537\n"
                "Description Quantity Unit Price Amount",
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
                "ocr_text": "INVOICE\nInvoice Number: INV-10001\nPage 1 of 2\n"
                "Description Quantity Unit Price Amount\nItem 1",
            },
            {
                "label": "invoice",
                "status": "HIGH EVIDENCE",
                "ocr_text": "Page 2 of 2\nContinued\nItem 2\nSubtotal\nSales Tax\nTotal Due",
            },
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])


if __name__ == "__main__":
    unittest.main()
