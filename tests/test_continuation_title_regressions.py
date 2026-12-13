import unittest

from app import engine
from app.segmentation import segment_pages


class ContinuationTitleRegressionTests(unittest.TestCase):
    def test_negated_invoice_phrase_in_challan_continuation_is_not_a_title(self):
        continuation_text = (
            "5  Item Alpha  1  10.00  10.00\n"
            "6  Item Beta   1  10.00  10.00\n"
            "7  Item Gamma  1  10.00  10.00\n"
            "8  Item Delta  1  10.00  10.00\n"
            "Total 40.00\n"
            "Goods sent for supply; this is not a tax invoice."
        )
        self.assertIsNone(engine.document_title(continuation_text))

        pages = [
            {
                "label": "delivery_challan",
                "status": "HIGH EVIDENCE",
                "ocr_text": "DELIVERY CHALLAN\nChallan No: DC-1001\nAcme Supplies Ltd.",
            },
            {
                "label": "invoice",
                "status": "HIGH EVIDENCE",
                "ocr_text": continuation_text,
            },
        ]
        self.assertEqual(segment_pages(pages), [[0, 1]])

    def test_same_invoice_identity_continues_across_copy_markers(self):
        markers = (
            "Original for Recipient",
            "Duplicate for Transporter",
            "Triplicate for Record",
            "Quadruplicate for Audit",
            "Customer copy",
            "Office copy",
            "Transporter copy",
            "",
        )
        pages = []
        for marker in markers:
            pages.append({
                "label": "invoice",
                "status": "HIGH EVIDENCE",
                "ocr_text": "\n".join(filter(None, (
                    marker,
                    "TAX INVOICE",
                    "North Components Ltd.",
                    "Invoice Number: IN-1",
                    "Bill To: Acme Industries",
                    "Description Quantity Unit Price Amount",
                    "Grand Total 100.00",
                ))),
            })

        self.assertEqual(segment_pages(pages), [list(range(len(markers)))])

    def test_invoice_copy_pages_split_when_document_identity_differs(self):
        base = (
            "Original for Recipient\nTAX INVOICE\nNorth Components Ltd.\n"
            "Invoice Number: IN-1\nBill To: Acme Industries\n"
            "Description Quantity Unit Price Amount\nGrand Total 100.00"
        )
        different_number = base.replace("IN-1", "IN-2")
        different_party = base.replace("Acme Industries", "Contoso Services")
        different_company = base.replace("North Components Ltd.", "South Components Ltd.")

        for other_page in (different_number, different_party, different_company):
            with self.subTest(other_page=other_page):
                pages = [
                    {"label": "invoice", "status": "HIGH EVIDENCE", "ocr_text": base},
                    {"label": "invoice", "status": "HIGH EVIDENCE", "ocr_text": other_page},
                ]
                self.assertEqual(segment_pages(pages), [[0], [1]])


if __name__ == "__main__":
    unittest.main()
