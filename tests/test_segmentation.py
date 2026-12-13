import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from PIL import Image

from app.categories import DOCUMENT_TITLES, LABELS
from app.config import DEFAULT_CONFIG
from app import engine, pdf_output
from app.segmentation import (
    inherit_continuation_types,
    mark_mixed_document_pages,
    segment_pages,
)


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
    def test_multiple_invoice_numbers_on_one_page_becomes_unknown(self):
        results = [page(
            "invoice",
            "INVOICE # BPXINV-00550\nINVOICE # BPXINV-00551\nDescription Quantity Amount",
        )]

        mark_mixed_document_pages(results)

        self.assertEqual(results[0]["label"], "UNKNOWN")
        self.assertEqual(results[0]["status"], "LOW EVIDENCE")
        self.assertTrue(results[0]["mixed_document_conflict"])
        self.assertEqual(segment_pages(results), [[0]])

    def test_multiple_aadhaar_identities_on_one_page_becomes_unknown(self):
        results = [page(
            "aadhaar",
            "Aadhaar Number: 1234 5678 9012\nName: Alice Person\n"
            "Aadhaar Number: 9876 5432 1098\nName: Bob Person",
        )]

        mark_mixed_document_pages(results)

        self.assertEqual(results[0]["label"], "UNKNOWN")

    def test_multiple_person_names_detect_aadhaar_conflict_without_ids(self):
        results = [page("aadhaar", "Name: Alice Person\nName: Bob Person")]

        mark_mixed_document_pages(results)

        self.assertEqual(results[0]["label"], "UNKNOWN")

    def test_multiple_purchase_order_numbers_on_one_page_becomes_unknown(self):
        results = [page(
            "purchase_order",
            "Purchase Order Number: PO-10001\nPO No: PO-10002\nSupplier: Example",
        )]

        mark_mixed_document_pages(results)

        self.assertEqual(results[0]["label"], "UNKNOWN")

    def test_multiple_type_specific_ids_are_detected_for_supported_types(self):
        examples = [
            ("credit_note", "Credit Note No: CN-1001\nCredit Note No: CN-1002"),
            ("debit_note", "Debit Note No: DN-1001\nDebit Note No: DN-1002"),
            ("receipt", "Receipt No: RC-1001\nReceipt No: RC-1002"),
            ("quotation", "Quotation No: QT-1001\nQuotation No: QT-1002"),
            ("vendor_agreement", "Agreement No: AG-1001\nAgreement No: AG-1002"),
            ("pan", "Permanent Account Number: ABCDE1234F\nPAN No: FGHIJ5678K"),
            ("passport", "Passport No: A12345678\nPassport No: B98765432"),
            ("driving_licence", "Driving Licence No: DL12345\nDriving Licence No: DL98765"),
            ("bank_statement", "Account No: 12345678\nAccount No: 98765432"),
            ("cancelled_cheque", "Cheque No: CHQ1001\nCheque No: CHQ1002"),
            ("delivery_challan", "Challan No: DC-1001\nChallan No: DC-1002"),
            ("eway_bill", "E-Way Bill No: EWB1001\nE-Way Bill No: EWB1002"),
            ("lorry_receipt", "LR No: LR-1001\nLR No: LR-1002"),
            ("address_proof", "Consumer Number: C1001\nConsumer Number: C1002"),
            ("payment_proof", "Transaction ID: TX1001\nTransaction ID: TX1002"),
            ("declaration", "Reference No: RF-1001\nReference No: RF-1002"),
            ("others", "Document Number: DOC1001\nDocument Number: DOC1002"),
        ]
        for label, text in examples:
            with self.subTest(label=label):
                results = [page(label, text)]

                mark_mixed_document_pages(results)

                self.assertEqual(results[0]["label"], "UNKNOWN")

    def test_same_invoice_across_pages_stays_one_document(self):
        results = [
            page("invoice", "Invoice Number: INV-10001\nPage 1 of 2\nDescription Qty Amount"),
            page("invoice", "Invoice Number: INV-10001\nPage 2 of 2\nDescription Qty Amount"),
        ]

        mark_mixed_document_pages(results)

        self.assertEqual([result["label"] for result in results], ["invoice", "invoice"])
        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_repeated_same_identity_and_other_type_reference_is_not_a_conflict(self):
        results = [page(
            "invoice",
            "Invoice Number: INV-10001\nInvoice Number: INV-10001\nPO Number: PO-30001",
        )]

        mark_mixed_document_pages(results)

        self.assertEqual(results[0]["label"], "invoice")

    def test_mixed_identity_threshold_is_configurable(self):
        results = [page(
            "purchase_order",
            "PO Number: PO-10001\nPO Number: PO-10002",
        )]

        mark_mixed_document_pages(results, {"minimum_distinct_identifiers": 3})

        self.assertEqual(results[0]["label"], "purchase_order")

    def test_conflicting_page_cannot_be_reclassified_by_continuation_inheritance(self):
        results = [
            page("invoice", "Invoice Number: INV-10001\nPage 1 of 2"),
            page("invoice", "Invoice Number: INV-20001\nInvoice Number: INV-20002\nPage 2 of 2"),
        ]
        mark_mixed_document_pages(results)

        inherit_continuation_types(results)

        self.assertEqual(results[1]["label"], "UNKNOWN")

    def test_separate_invoices_with_same_customer_are_not_merged(self):
        results = [
            page("invoice", "Tax Invoice\nInvoice Number: INV-10001\nBill To: Acme\nGrand Total 100"),
            page("invoice", "Tax Invoice\nInvoice Number: INV-10002\nBill To: Acme\nGrand Total 200"),
            page("invoice", "Tax Invoice\nInvoice Number: INV-10003\nBill To: Acme\nGrand Total 300"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1], [2]])

    def test_two_different_invoices_back_to_back_split(self):
        results = [
            page("invoice", "Tax Invoice\nInvoice Number: INV-10001\nBill To: Acme"),
            page("invoice", "Tax Invoice\nInvoice Number: INV-10002\nBill To: Acme"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_invoice_followed_by_purchase_order_splits(self):
        results = [
            page("invoice", "Tax Invoice\nInvoice Number: INV-10001"),
            page("purchase_order", "Purchase Order\nPO Number: PO-20001"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_two_aadhaar_cards_of_different_people_split(self):
        results = [
            page("aadhaar", "Aadhaar Number: 1234 5678 9012\nName: Jane Doe"),
            page("aadhaar", "Aadhaar Number: 4321 8765 1098\nName: John Doe"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_blank_page_between_documents_stays_separate(self):
        results = [
            page("invoice", "Invoice Number: INV-10001"),
            page("BLANK_PAGE", "", status="BLANK RULE"),
            page("invoice", "Invoice Number: INV-10002"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1], [2]])

    def test_high_scoring_reference_page_inherits_first_page_type(self):
        results = [
            page("credit_note", "Credit Note\nCredit Note Number: CN-1001\nVendor: Acme"),
            page("invoice", "Against Invoice No: INV-10001\nVendor: Acme"),
        ]
        results[1]["ocr_scores"] = {"invoice": 0.99}

        inherit_continuation_types(results)

        self.assertEqual([result["label"] for result in results], ["credit_note", "credit_note"])
        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_body_mentions_of_document_types_are_not_headings(self):
        text = (
            "Please review the invoice, cheque, and licence details below.\n"
            "Item Description Quantity Amount"
        )
        address_text = (
            "Address D/O Ramesh Verma, Flat 204\n"
            "This is proof of identity, not of citizenship."
        )

        self.assertIsNone(engine.document_title(text))
        self.assertIsNone(engine.document_title(address_text))

    def test_title_phrases_on_shared_lines_are_detected_but_body_mentions_are_not(self):
        examples = {
            "DELIVERY CHALLAN                            Goods sent against a tax invoice": "delivery_challan",
            "SAI GANESH ROADLINES        CONSIGNMENT NOTE / LORRY RECEIPT   Consignor's Copy": "lorry_receipt",
            "Please review the delivery challan and confirm the goods received.": None,
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(engine.document_title(text), expected)

    def test_titled_challan_lorry_receipt_and_vendor_agreement_split(self):
        results = [
            page("delivery_challan", "DELIVERY CHALLAN  Goods sent against an invoice"),
            page("lorry_receipt", "SAI GANESH ROADLINES  CONSIGNMENT NOTE / LORRY RECEIPT  Consignor's Copy"),
            page("vendor_agreement", "VENDOR AGREEMENT  Terms and conditions"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1], [2]])

    def test_title_type_wins_over_generic_logistics_keywords(self):
        text = (
            "DELIVERY CHALLAN                            Goods sent against a tax invoice\n"
            "Consignor: Acme Logistics\nConsignee: Northwind Stores\n"
            "Transporter: Roadways Ltd\nVehicle No: TRK12345\nQuantity: 10"
        )
        with (
            patch("app.engine.run_ocr", return_value=(text, [])),
            patch("app.engine.ink_ratio", return_value=0.2),
            patch.object(engine.IMAGE, "state", "unavailable"),
        ):
            result = engine.classify_page(Image.new("RGB", (100, 100), "white"), DEFAULT_CONFIG)

        self.assertEqual(result["label"], "delivery_challan")

    def test_supported_title_with_descriptor_remains_supported(self):
        self.assertEqual(
            engine.document_title("ADDRESS PROOF - RESIDENCE CERTIFICATE"),
            "address_proof",
        )

    def test_long_supported_title_variants_and_generic_circular_are_recognized(self):
        examples = {
            "CERTIFICATE OF RESIDENCE / ADDRESS PROOF": "address_proof",
            "SELF-DECLARATION AND COMPLIANCE UNDERTAKING": "declaration",
            "PERMANENT ACCOUNT NUMBER CARD (SPECIMEN)": "pan",
            "PAYMENT CONFIRMATION ADVICE": "payment_proof",
            "INTERNAL ADMINISTRATIVE CIRCULAR": "others",
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(engine.document_title(text), expected)

    def test_repeated_invoice_heading_with_identifier_and_party_aliases_splits(self):
        results = [
            page(
                "invoice",
                "TAX INVOICE\nNorth Components Ltd.\n"
                "Invoice No VPC/2026/1001\nBilled to: Meridian Engineering Ltd.",
            ),
            page(
                "invoice",
                "COMMERCIAL INVOICE\nSouth Office Supplies Ltd.\n"
                "Bill No DOS/2026/2001\nCustomer Name Crestline Services Ltd.",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_repeated_bank_heading_with_account_and_holder_aliases_splits(self):
        results = [
            page(
                "bank_statement",
                "STATEMENT OF ACCOUNT\nNorth Bank Ltd.\n"
                "Account No 100001\nAccount Holder Jane Doe",
            ),
            page(
                "bank_statement",
                "SAVINGS ACCOUNT STATEMENT\nSouth Bank Ltd.\n"
                "A/C Number 200002\nCustomer Name Alex Roe",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_repeated_invoice_heading_with_identical_identity_continues(self):
        results = [
            page(
                "invoice",
                "TAX INVOICE\nNorth Components Ltd.\n"
                "Invoice No INV-10001\nBilled to: Meridian Engineering Ltd.",
            ),
            page(
                "invoice",
                "COMMERCIAL INVOICE\nNorth Components Ltd.\n"
                "Invoice Number: INV-10001\nCustomer Name: Meridian Engineering Ltd.",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_untitled_page_with_same_party_uses_normalized_party_alias(self):
        results = [
            page(
                "invoice",
                "Tax Invoice\nInvoice No: INV-10001\nBilled to: Meridian Engineering Ltd.",
            ),
            page("invoice", "Customer Name: Meridian Engineering Ltd.\nItem Description Quantity"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_page_three_alias_conflict_is_checked_against_group_first_page(self):
        results = [
            page("bank_statement", "Account No: 100001\nAccount Holder: Jane Doe"),
            page("bank_statement", "Customer Name: Jane Doe\nTransaction Date Amount"),
            page("bank_statement", "A/C Number: 200002\nName: Jane Doe"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1], [2]])

    def test_unknown_title_with_different_organization_starts_others_document(self):
        results = [
            page(
                "bank_statement",
                "Statement of Account\nNorth Bank Ltd.\n"
                "Account No: 100001\nAccount Holder: Jane Doe",
            ),
            page("bank_statement", "Account Holder: Jane Doe\nTransaction Date Amount"),
            page(
                "others",
                "FACILITY OPERATIONS CIRCULAR\nSouth Services Ltd.\n"
                "Circular No: SC-20001\nIssue Date: 01 Jan 2026",
            ),
        ]

        inherit_continuation_types(results)

        self.assertEqual([result["label"] for result in results], [
            "bank_statement", "bank_statement", "others",
        ])
        self.assertEqual(segment_pages(results), [[0, 1], [2]])

    def test_unknown_title_with_different_document_number_starts_others_document(self):
        results = [
            page(
                "others",
                "FACILITY INSPECTION REPORT\nNorth Services Ltd.\n"
                "Report No: RP-10001\nIssue Date: 01 Jan 2026",
            ),
            page(
                "others",
                "FACILITY INSPECTION REPORT\nNorth Services Ltd.\n"
                "Report No: RP-20001\nIssue Date: 02 Jan 2026",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_declaration_continuation_starting_mid_sentence_stays_together(self):
        results = [
            page(
                "declaration",
                "Annual Compliance Declaration\nRef No: DC-1001\n"
                "I hereby confirm the particulars listed below.",
            ),
            page(
                "declaration",
                "regulatory authority as of the date of this declaration.\n"
                "The information above is true and correct.",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_table_mentions_of_type_words_are_not_headings_or_boundaries(self):
        results = [
            page("receipt", "Receipt\nReceipt No: RC-1001\nReceived from: Acme"),
            page(
                "cancelled_cheque",
                "Item     Invoice     Cheque     Licence     Qty\n"
                "Parts    1           1          1            2",
            ),
        ]

        self.assertIsNone(engine.document_title(results[1]["ocr_text"]))
        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_passport_details_text_is_not_a_different_passport_number(self):
        results = [
            page("passport", "PASSPORT (SPECIMEN)\nPassport No: Z0000000\nSurname: Verma"),
            page("passport", "Old Passport details: None\nAddress: Sample Residency"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_first_page_title_for_each_supported_type_splits_from_prior_document(self):
        titles = {label: phrases[0] for label, phrases in DOCUMENT_TITLES.items()}
        titles["others"] = "Equipment Maintenance Report"
        for label in LABELS:
            title = titles[label]
            previous_label = "credit_note" if label == "invoice" else "invoice"
            previous_text = (
                "Credit Note\nCredit Note No: CN-1001"
                if previous_label == "credit_note"
                else "Tax Invoice\nInvoice No: INV-1001"
            )
            current_text = f"{title.upper()} (SPECIMEN)"
            with self.subTest(label=label):
                self.assertEqual(engine.document_title(current_text), label)
                self.assertEqual(
                    segment_pages([
                        page(previous_label, previous_text),
                        page(label, current_text),
                    ]),
                    [[0], [1]],
                )

    def test_high_evidence_different_type_with_own_id_starts_new_document(self):
        results = [
            page("invoice", "Tax Invoice\nInvoice No: INV-1001"),
            page("pan", "PAN: ABCDE1234F\nName: Alice Person"),
        ]

        self.assertEqual(engine.document_title(results[1]["ocr_text"]), None)
        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_high_evidence_different_type_with_title_like_top_line_splits(self):
        results = [
            page("invoice", "Tax Invoice\nInvoice No: INV-1001"),
            page("payment_proof", "PAYMENT AUTHORIZATION ADVICE\nPayer: Acme"),
        ]

        self.assertIsNone(engine.document_title(results[1]["ocr_text"]))
        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_high_evidence_type_mismatch_without_title_or_id_does_not_split(self):
        results = [
            page("receipt", "Receipt\nReceipt No: RC-1001\nReceived from: Acme"),
            page(
                "cancelled_cheque",
                "Mode: NEFT and cheque\nCashier signature",
                status="HIGH EVIDENCE",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_payment_advice_continues_through_invoice_rows(self):
        results = [
            page(
                "payment_proof",
                "PAYMENT CONFIRMATION ADVICE\nTransaction ID: TX10001\n"
                "Payment Date: 01 Jan 2026\nAmount Paid: 500",
            ),
            page(
                "invoice",
                "Invoice No   Invoice Date   Invoice Amount\n"
                "INV-10001    01 Jan 2026    200\n"
                "INV-10002    02 Jan 2026    300",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_untitled_invoice_with_own_number_and_party_starts_new_document(self):
        results = [
            page("invoice", "Tax Invoice\nInvoice Number: INV-10001\nBill To: Acme"),
            page(
                "invoice",
                "Invoice Number: INV-20001\nBill To: Northwind\n"
                "Invoice Date: 02 Jan 2026",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_page_three_conflict_is_checked_against_page_one(self):
        results = [
            page("invoice", "Invoice Number: INV-10001\nBill To: Acme"),
            page("invoice", "Bill To: Acme\nDescription Quantity Amount"),
            page("invoice", "Invoice Number: INV-20001\nBill To: Acme"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1], [2]])

    def test_repeated_invoice_title_splits_on_changed_customer_vendor_or_date(self):
        first = "Tax Invoice\nCustomer: Acme\nVendor: Seller Ltd\nInvoice Date: 01 Jan 2026"
        examples = [
            first.replace("Customer: Acme", "Customer: Northwind"),
            first.replace("Vendor: Seller Ltd", "Vendor: Other Seller"),
            first.replace("Invoice Date: 01 Jan 2026", "Invoice Date: 02 Jan 2026"),
        ]
        for second in examples:
            with self.subTest(second=second):
                results = [page("invoice", first), page("invoice", second)]
                self.assertEqual(segment_pages(results), [[0], [1]])

    def test_untitled_page_splits_on_changed_customer_account_or_document_number(self):
        examples = [
            [
                page("invoice", "Invoice Number: INV-10001\nBill To: Acme"),
                page("invoice", "Bill To: Northwind"),
            ],
            [
                page("bank_statement", "Account Number: AC-10001\nAccount Holder: Jane Doe"),
                page("bank_statement", "Account Number: AC-20001\nAccount Holder: Jane Doe"),
            ],
            [
                page("invoice", "Invoice Number: INV-10001"),
                page("invoice", "Invoice Number: INV-20001"),
            ],
        ]
        for results in examples:
            with self.subTest(pages=[result["ocr_text"] for result in results]):
                self.assertEqual(segment_pages(results), [[0], [1]])

    def test_totals_and_closing_balance_do_not_split_signoff_pages(self):
        examples = [
            [
                page("invoice", "Invoice Number: INV-10001\nGrand Total: 100"),
                page("invoice", "Authorized Signatory\nTerms and Conditions"),
            ],
            [
                page("bank_statement", "Bank Statement\nAccount Number: AC-10001\nClosing Balance: 100"),
                page("bank_statement", "Authorized Signatory\nTerms and Conditions"),
            ],
        ]
        for results in examples:
            with self.subTest(pages=[result["ocr_text"] for result in results]):
                self.assertEqual(segment_pages(results), [[0, 1]])

    def test_purchase_order_continues_through_vendor_signature_caption(self):
        results = [
            page(
                "purchase_order",
                "PURCHASE ORDER\nVendor: Kaveri Office Systems Pvt Ltd\n"
                "PO Number: PO-30001\nGrand Total: 100",
            ),
            page(
                "invoice",
                "Grand Total: 100\nVendor acceptance signature",
            ),
        ]

        inherit_continuation_types(results)

        self.assertEqual([result["label"] for result in results], ["purchase_order", "purchase_order"])
        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_purchase_order_with_different_vendor_still_splits(self):
        first = (
            "PURCHASE ORDER\nPO Number: PO-30001\n"
            "Vendor: Kaveri Office Systems Pvt Ltd\nOrder Date: 01 Jan 2026"
        )
        second = first.replace("Kaveri Office Systems Pvt Ltd", "Other Traders LLP")
        results = [page("purchase_order", first), page("purchase_order", second)]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_unknown_title_outside_supported_types_is_classified_as_others(self):
        text = "EQUIPMENT MAINTENANCE REPORT\nReport No: MR-2026-118\nSite: Example"
        with (
            patch("app.engine.run_ocr", return_value=(text, [])),
            patch("app.engine.ink_ratio", return_value=0.2),
            patch.object(engine.IMAGE, "state", "unavailable"),
        ):
            result = engine.classify_page(Image.new("RGB", (100, 100), "white"), DEFAULT_CONFIG)

        self.assertEqual(result["label"], "others")

    def test_unknown_titled_utility_bill_with_conflicting_party_starts_others_document(self):
        results = [
            page(
                "bank_statement",
                "Bharat Union Bank\nSTATEMENT OF ACCOUNT\n"
                "Account Holder: Lata Thakur\nAccount No: 141375674374722",
            ),
            page(
                "address_proof",
                "Gridline Electricity Supply\nBILL OF SUPPLY\n"
                "Consumer Name: Kavita Mehta\nConsumer No: 5827232264",
                status="REVIEW REQUIRED",
            ),
        ]

        inherit_continuation_types(results)

        self.assertEqual(engine.document_title("BILL OF SUPPLY"), "others")
        self.assertEqual([result["label"] for result in results], ["bank_statement", "others"])
        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_untitled_bank_statement_page_with_same_party_and_page_footer_continues(self):
        results = [
            page(
                "bank_statement",
                "Bharat Union Bank\nAccount Holder: Lata Thakur\n"
                "Account No: 141375674374722\nPage 1 of 2",
            ),
            page(
                "bank_statement",
                "Bharat Union Bank\nAccount Holder: Lata Thakur\n"
                "Account No: 141375674374722\nPage 1 of 2",
            ),
        ]

        inherit_continuation_types(results)

        self.assertEqual([result["label"] for result in results], ["bank_statement", "bank_statement"])
        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_inherited_unknown_or_low_text_page_sets_review_flag(self):
        examples = [
            [
                page("invoice", "Invoice Number: INV-10001"),
                page("UNKNOWN", "Continuation page with readable text", status="LOW EVIDENCE"),
            ],
            [
                page("invoice", "Invoice Number: INV-10001"),
                page("invoice", "x"),
            ],
        ]
        for results in examples:
            with self.subTest(current=results[1]["ocr_text"]):
                inherit_continuation_types(results)
                groups = segment_pages(results)
                docs = pdf_output.build_documents(results, [], groups=groups)

                self.assertEqual(groups, [[0, 1]])
                self.assertTrue(docs[0]["needs_review"])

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

    def test_aadhaar_front_and_back_continue_until_different_person(self):
        results = [
            page("aadhaar", "Aadhaar Number: 1234 5678 9012\nName: Jane Doe"),
            page("aadhaar", "Name: Jane Doe\nAddress: 10 Main Road\nVID: 1234 5678 9012"),
            page("aadhaar", "Aadhaar Number: 1234 5678 9012\nName: Jane Doe"),
            page("aadhaar", "Aadhaar Number: 4321 8765 1098\nName: John Doe"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1, 2], [3]])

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

    def test_repeated_statement_heading_without_conflicting_identity_continues(self):
        results = [
            page("bank_statement", "Bank Statement\nTransaction Date Amount"),
            page("bank_statement", "Statement of Account\nTransaction Date Amount"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_repeated_statement_heading_with_different_account_or_period_splits(self):
        examples = [
            [
                page("bank_statement", "Bank Statement\nAccount Number: 12345678\nStatement Period: Jan 2026"),
                page("bank_statement", "Bank Statement\nAccount Number: 87654321\nStatement Period: Jan 2026"),
            ],
            [
                page("bank_statement", "Bank Statement\nAccount Number: 12345678\nStatement Period: Jan 2026"),
                page("bank_statement", "Bank Statement\nAccount Number: 12345678\nStatement Period: Feb 2026"),
            ],
        ]
        for results in examples:
            with self.subTest(pages=[result["ocr_text"] for result in results]):
                self.assertEqual(segment_pages(results), [[0], [1]])

    def test_gemini_invoice_body_continuation_marker_merges_final_page(self):
        results = [
            page(
                "invoice",
                "Apex Industrial Supplies Pvt. Ltd. TAX INVOICE\n"
                "Invoice No: INV-2026-8410\nBilled To: Kaveri Precision Engineering Ltd.\n"
                "Item Code Material Description Qty Unit Price Amount\n"
                "LUB-902 Synthetic Gear Oil 8 3650.00 29200.00\n"
                "Continued on next page...\nMTR-112 Three-Phase Induction Motor 4 14500.00 58000.00\n"
                "Apex Industrial Supplies Pvt. Ltd. Page 1 of 1",
            ),
            page(
                "invoice",
                "TBK-035 DIN-Rail Feed-Through Terminal Block 100 95.00 9500.00\n"
                "Subtotal 467280.00\nGrand Total (INR) 551390.40\n"
                "Authorized Signatory Apex Industrial Supplies Pvt. Ltd.\nPage 1 of 1",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_gemini_bank_statement_matches_period_bank_and_transaction_sequence(self):
        results = [
            page(
                "bank_statement",
                "National Commercial Bank of India STATEMENT OF ACCOUNT\n"
                "Account Holder: Kaveri Precision Engineering Ltd.\n"
                "Account No: 01042000884192\n"
                "Period: 01 November 2026 to 30 November 2026\n"
                "Txn Date Narration Debit Credit Balance\n"
                "26 Nov 2026 RTGS Dr Apex Industrial 524061.60 1291538.40\n"
                "28 Nov 2026 CHQ 409115 Logistics and Freight 54200.00 1512338.40\n"
                "National Commercial Bank of India\nPage 1 of 1",
            ),
            page(
                "bank_statement",
                "29 Nov 2026 NEFT Dr Monthly Payroll 612000.00 900338.40\n"
                "30 Nov 2026 Bank Service Charges 338.40 900000.00\n"
                "Opening Balance (01 Nov 2026) 1450000.00\n"
                "Closing Balance (30 Nov 2026) 900000.00\n"
                "End of Statement\nNational Commercial Bank of India\nPage 1 of 1",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_gemini_purchase_order_marker_merges_across_pages(self):
        results = [
            page(
                "purchase_order",
                "Malabar Marine & Logistics Corp. PURCHASE\n"
                "Willingdon Island Harbour Road, Kochi 682003\n"
                "32AABCM6612P1Z9 ORDER\nPO Number: PO-MML-2026-4418\n"
                "Line Item Specification Qty Line Total\n"
                "12 Galvanized Stud-Link Anchor Chain\n"
                "Schedule of ordered items continued on Page 2...",
            ),
            page(
                "purchase_order",
                "PURCHASE ORDER TERMS & TOTAL VALUE\n"
                "1. Inspection & Certification\n2. Delivery Location\n"
                "Net Order Value 1496700.00\nTotal PO Value (INR) 1766106.00",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_gemini_vendor_agreement_sequential_clauses_and_footer_merge(self):
        results = [
            page(
                "vendor_agreement",
                "MASTER VENDOR SERVICES AGREEMENT\n"
                "Agreement Reference: MSA-2026-071\n"
                "1. SCOPE OF SERVICES\n2. TERM AND RENEWAL\n"
                "3. FEES AND INVOICING\n4. CONFIDENTIALITY AND DATA PROTECTION\n"
                "5. INTELLECTUAL PROPERTY RIGHTS\n"
                "6. TERMINATION FOR CAUSE OR CONVENIENCE\n"
                "Master Vendor Services Agreement\nPage 1 of 1",
            ),
            page(
                "vendor_agreement",
                "7. LIMITATION OF LIABILITY\n"
                "8. GOVERNING LAW AND DISPUTE RESOLUTION\n"
                "IN WITNESS WHEREOF, the parties hereto have caused this Agreement to be executed.\n"
                "Name: Dr. Meenakshi Sundaram\nName: Karthik Viswanathan\n"
                "Master Vendor Services Agreement\nPage 1 of 1",
            ),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_invoice_pages_with_same_number_and_sequential_pagination_continue(self):
        results = [
            page("invoice", "Invoice Number: INV-10001\nDescription Qty Rate Amount\nPage 1 of 2"),
            page("invoice", "Invoice Number: INV-10001\nDescription Qty Rate Amount\nPage 2 of 2"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_continuing_table_without_repeated_invoice_number_continues(self):
        results = [
            page("invoice", "Invoice Number: INV-10001\nBill To: Acme Tools\nPage 1 of 3\n"
                 "Description Quantity Unit Price Amount\nWidget 2 5 10"),
            page("invoice", "Bill To: Acme Tools\nPage 2 of 3\n"
                 "Description Quantity Unit Price Amount\nGadget 3 4 12"),
            page("invoice", "Bill To: Acme Tools\nPage 3 of 3\n"
                 "Description Quantity Unit Price Amount\nPart 4 2 8"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1, 2]])

    def test_multi_page_invoice_continuation_writes_one_pdf(self):
        results = [
            page("invoice", "Invoice Number: INV-10101\nBill To: Acme Tools\nPage 1 of 3\n"
                 "Description Quantity Unit Price Amount\nWidget 2 5 10"),
            page("invoice", "Bill To: Acme Tools\nPage 2 of 3\n"
                 "Description Quantity Unit Price Amount\nGadget 3 4 12"),
            page("invoice", "Bill To: Acme Tools\nPage 3 of 3\n"
                 "Description Quantity Unit Price Amount\nPart 4 2 8"),
        ]
        mark_mixed_document_pages(results)
        groups = segment_pages(results)
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["overwrite_existing"] = True

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "continued-invoice.pdf"
            source_doc = pymupdf.open()
            for number in range(1, 4):
                source_page = source_doc.new_page()
                source_page.insert_text((72, 72), f"Invoice page {number}")
            source_doc.save(source)
            source_doc.close()

            _, files = pdf_output.write_outputs(
                source, results, root / "output", cfg, groups=groups
            )

            self.assertEqual(len(files), 1)
            self.assertEqual(files[0]["pages"], [1, 2, 3])
            output_doc = pymupdf.open(files[0]["file"])
            self.assertEqual(len(output_doc), 3)
            output_doc.close()

    def test_matching_table_headers_alone_do_not_merge_separate_invoices(self):
        results = [
            page("invoice", "INVOICE\nInvoice No: INV-20001\nBill To: Acme\n"
                 "Description Quantity Unit Price Amount\nWidget 2 5 10"),
            page("invoice", "INVOICE\nInvoice No: INV-20002\nBill To: Acme\n"
                 "Description Quantity Unit Price Amount\nGadget 3 4 12"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_same_invoice_can_continue_with_a_different_table_layout(self):
        results = [
            page("invoice", "Invoice Number: INV-31001\nPage 1 of 2\n"
                 "Description Qty Rate Amount\nWidget 2 5 10"),
            page("invoice", "Invoice Number: INV-31001\nPage 2 of 2\n"
                 "Item Details Units Price Tax Total\nGadget 3 4 2 14"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_invoice_number_missing_on_continuation_uses_multiple_signals(self):
        results = [
            page("invoice", "Invoice Number: INV-32001\nBill To: Acme Tools\nPage 1 of 3\n"
                 "Description Quantity Unit Price Amount\nWidget 2 5 10"),
            page("invoice", "Bill To: Acme Tools\nPage 2 of 3\n"
                 "Description Quantity Unit Price Amount\nGadget 3 4 12"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_invoice_number_missing_without_explicit_evidence_continues(self):
        results = [
            page("invoice", "Invoice Number: INV-33001\nDescription Quantity Unit Price Amount"),
            page("invoice", "Description Quantity Unit Price Amount\nGadget 3 4 12"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_customer_mismatch_splits_even_when_invoice_number_matches(self):
        results = [
            page("invoice", "Invoice Number: INV-33501\nBill To: Acme Tools\nPage 1 of 2\n"
                 "Description Quantity Unit Price Amount"),
            page("invoice", "Invoice Number: INV-33501\nBill To: Northwind Parts\nPage 2 of 2\n"
                 "Description Quantity Unit Price Amount"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_grand_total_before_new_invoice_heading_splits(self):
        results = [
            page("invoice", "Invoice Number: INV-34001\nDescription Quantity Unit Price Amount\nGrand Total 100"),
            page("invoice", "INVOICE\nInvoice Number: INV-34002\nDescription Quantity Unit Price Amount\nGrand Total 200"),
        ]

        self.assertEqual(segment_pages(results), [[0], [1]])

    def test_error_page_splits_but_untitled_low_information_page_continues(self):
        error_results = [
            page("invoice", "Invoice Number: INV-35001\nPage 1 of 2"),
            page("invoice", "Invoice Number: INV-35001\nPage 2 of 2", status="ERROR"),
        ]
        missing_information = [
            page("invoice", "Invoice Number: INV-36001"),
            page("invoice", "unreadable"),
        ]

        self.assertEqual(segment_pages(error_results), [[0], [1]])
        self.assertEqual(segment_pages(missing_information), [[0, 1]])

    def test_invoice_continuation_ignores_legacy_missing_id_threshold(self):
        results = [
            page("invoice", "Invoice Number: INV-37001\nBill To: Acme Tools\nPage 1 of 2\n"
                 "Description Quantity Unit Price Amount"),
            page("invoice", "Bill To: Acme Tools\nPage 2 of 2\n"
                 "Description Quantity Unit Price Amount"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])
        self.assertEqual(
            segment_pages(results, {"minimum_missing_id_signals": 4}),
            [[0, 1]],
        )

    def test_optional_structural_table_geometry_supports_continuation(self):
        results = [
            page("invoice", "Bill To: Acme Tools\nDescription Quantity Amount\nRows continue"),
            page("invoice", "Bill To: Acme Tools\nDescription Quantity Amount\nMore rows"),
        ]
        results[0].update(
            page_height=1000,
            page_width=800,
            blocks=[{"type": "table", "bbox": [40, 750, 760, 990], "columns": [40, 760]}],
        )
        results[1].update(
            page_height=1000,
            page_width=800,
            blocks=[{"type": "table", "bbox": [40, 10, 760, 350], "columns": [40, 760]}],
        )

        self.assertEqual(segment_pages(results), [[0, 1]])

    def test_repeated_invoice_heading_without_new_number_continues(self):
        results = [
            page("invoice", "Tax Invoice\nDescription Quantity Unit Price Amount\nWidget 2 5 10"),
            page("invoice", "Tax Invoice\nDescription Quantity Unit Price Amount\nGadget 3 4 12"),
        ]

        self.assertEqual(segment_pages(results), [[0, 1]])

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
            page("purchase_order", "Purchase Order\nPurchase Order Number: PO-3001"),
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
