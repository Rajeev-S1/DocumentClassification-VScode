import copy
import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

from app.config import DEFAULT_CONFIG
from app import pdf_output
from app.segmentation import segment_pages


def page(label, text, status="HIGH EVIDENCE"):
    return {
        "label": label,
        "status": status,
        "ocr_text": text,
        "evidence_score": 0.9,
        "reason": "",
        "matched": {},
        "image_top": [],
    }


class SegmentPagesTests(unittest.TestCase):
    def test_separate_invoices_with_same_customer_are_not_merged(self):
        results = [
            page("invoice", "Tax Invoice\nInvoice Number: INV-10001\nBill To: Acme\nGrand Total 100"),
            page("invoice", "Tax Invoice\nInvoice Number: INV-10002\nBill To: Acme\nGrand Total 200"),
            page("invoice", "Tax Invoice\nInvoice Number: INV-10003\nBill To: Acme\nGrand Total 300"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1], [2]])

    def test_pages_9_and_10_with_different_invoice_numbers_split(self):
        results = [
            page("invoice", "Invoice\nInvoice No: INV-9001\nGrand Total 100"),
            page("invoice", "Invoice\nInvoice No: INV-1001\nGrand Total 200"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_pages_11_and_12_with_different_invoice_numbers_split(self):
        results = [
            page("invoice", "Acme Invoice\nInvoice No: INV-1101"),
            page("invoice", "Acme Invoice\nInvoice No: INV-1201"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_fused_invoice_title_on_page_12_starts_a_new_invoice(self):
        results = [
            page("invoice", "Invoice\nInvoice #\nINV-23095\nDescription Qty Amount"),
            page("invoice", "Lotus Logistics Privte LimitedINVOICE\nNo. BL202293124\nParticulars Qty Rate Amount"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_invoice_0_4_regression_keeps_two_confirmed_pages_together(self):
        results = [
            page("invoice", "Invoice No: INV-004\nPage 1 of 2"),
            page("invoice", "Invoice No: INV-004\nPage 2 of 2"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_aadhaar_front_and_back_merge_but_following_front_starts_separately(self):
        results = [
            page("aadhaar", "Aadhaar Number: 1234 5678 9012\nName: Jane Doe"),
            page("aadhaar", "Name: Jane Doe\nAddress: 10 Main Road\nVID: 1234 5678 9012"),
            page("aadhaar", "Aadhaar Number: 1234 5678 9012\nName: Jane Doe"),
            page("aadhaar", "Aadhaar Number: 4321 8765 1098\nName: John Doe"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1], [2], [3]])

    def test_bank_statement_accounts_26_to_28_split_by_number_and_identity(self):
        results = [
            page("bank_statement", "Bank Statement\nBank Name: North Bank\nAccount Holder: Jane Doe\nAccount No: 26001"),
            page("bank_statement", "Statement of Account\nBank Name: North Bank\nAccount Holder: Jane Doe\nAccount No: 27001"),
            page("bank_statement", "Account Statement\nBank Name: South Bank\nAccount Holder: Alex Roe\nAccount No: 28001"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1], [2]])

    def test_same_account_number_still_splits_when_holder_or_bank_differs(self):
        results = [
            page("bank_statement", "Bank Statement\nBank Name: North Bank\nAccount Holder: Jane Doe\nAccount No: 123456"),
            page("bank_statement", "Statement of Account\nBank Name: South Bank\nAccount Holder: Alex Roe\nAccount No: 123456"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_pages_without_identifier_or_continuation_proof_split(self):
        results = [
            page("bank_statement", "Bank Statement\nTransaction Date Amount"),
            page("bank_statement", "Statement of Account\nTransaction Date Amount"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_invoice_pages_with_same_number_and_sequential_pagination_continue(self):
        results = [
            page("invoice", "Invoice Number: INV-10001\nDescription Qty Rate Amount\nPage 1 of 2"),
            page("invoice", "Invoice Number: INV-10001\nDescription Qty Rate Amount\nPage 2 of 2"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_continuing_table_without_repeated_invoice_number_continues(self):
        results = [
            page("invoice", "Invoice\nDescription Quantity Unit Price Amount\nWidget 2 5 10"),
            page("invoice", "Description Quantity Unit Price Amount\nGadget 3 4 12"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_new_document_heading_without_identifier_is_not_merged(self):
        results = [
            page("invoice", "Tax Invoice\nDescription Quantity Unit Price Amount\nWidget 2 5 10"),
            page("invoice", "Tax Invoice\nDescription Quantity Unit Price Amount\nGadget 3 4 12"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_supported_types_use_document_specific_identifiers(self):
        examples = [
            ("credit_note", "Credit Note Number: CN-3001"),
            ("debit_note", "Debit Note No: DN-3001"),
            ("receipt", "Receipt Number: RC-3001"),
            ("purchase_order", "Purchase Order Number: PO-3001"),
            ("quotation", "Quotation Number: QT-3001"),
            ("vendor_agreement", "Agreement No: AG-3001"),
            ("bank_statement", "Account Number: AC-3001"),
            ("delivery_challan", "Delivery Challan Number: DC-3001"),
            ("eway_bill", "E-Way Bill Number: EWB-3001"),
            ("lorry_receipt", "LR Number: LR-3001"),
        ]
        for label, identifier in examples:
            with self.subTest(label=label):
                results = [page(label, identifier), page(label, identifier)]
                self.assertEqual(segment_pages(results), [[0, 1]])

    def test_uncertain_and_special_pages_are_kept_separate(self):
        results = [
            page("UNKNOWN", "Unrecognized page"),
            page("UNKNOWN", "Another unrecognized page"),
            page("BLANK_PAGE", ""),
            page("invoice", "Invoice Number: INV-10001", status="ERROR"),
            page("invoice", "Invoice Number: INV-10001"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1], [2], [3], [4]])

    def test_grouping_drives_pdf_and_json_page_mapping(self):
        results = [
            page("invoice", "Invoice Number: INV-10001\nPage 1 of 2"),
            page("invoice", "Invoice Number: INV-10001\nPage 2 of 2"),
            page("invoice", "Tax Invoice\nInvoice Number: INV-10002\nGrand Total 200"),
            page("invoice", "Tax Invoice\nInvoice Number: INV-10003\nGrand Total 300"),
            page("purchase_order", "Purchase Order Number: PO-3001"),
        ]
        groups = segment_pages(results)
        self.assertEqual(groups, [[0, 1], [2], [3], [4]])
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["overwrite_existing"] = True

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "input.pdf"
            source_doc = pymupdf.open()
            for number in range(1, 6):
                source_page = source_doc.new_page()
                source_page.insert_text((72, 72), f"Source page {number}")
            source_doc.save(source)
            source_doc.close()

            job_dir, files = pdf_output.write_outputs(
                source, results, root / "output", cfg, name="input", groups=groups
            )
            json_path = pdf_output.write_json_report(
                root / "output", job_dir, "input.pdf", results, files, {}, cfg, groups=groups
            )

            expected_pages = [[1, 2], [3], [4], [5]]
            self.assertEqual([entry["pages"] for entry in files], expected_pages)
            self.assertEqual(len(files), 4)
            self.assertEqual(sum(entry["folder"] == "invoice" for entry in files), 3)
            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual([doc["pages"] for doc in report["documents"]], expected_pages)
            self.assertEqual(
                [doc["output_file"] for doc in report["documents"]],
                [entry["file"] for entry in files],
            )
            for entry, pages in zip(files, expected_pages):
                output_doc = pymupdf.open(entry["file"])
                self.assertEqual(len(output_doc), len(pages))
                output_doc.close()


if __name__ == "__main__":
    unittest.main()
