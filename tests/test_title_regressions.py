import unittest

from app import engine
from app.config import DEFAULT_CONFIG


class SharedLineTitleRegressionTests(unittest.TestCase):
    def test_wrapped_title_in_right_column_uses_known_title_phrase(self):
        text = (
            "Institution Name                    STATEMENT OF\n"
            "Branch Code 123                    ACCOUNT"
        )

        self.assertEqual(engine.document_title(text), "bank_statement")

    def test_shared_column_title_fragment_does_not_create_others(self):
        text = "Institution of Commerce                    STATEMENT OF"

        self.assertIsNone(engine.document_title(text))


class InvoiceCopyTitleDiagnosticTests(unittest.TestCase):
    def test_copy_qualifier_does_not_replace_repeated_invoice_title(self):
        qualifiers = (
            "Copy for Recipient",
            "Copy for Transporter",
            "Copy for Record",
            "Copy for Audit",
        )

        for qualifier in qualifiers:
            with self.subTest(qualifier=qualifier):
                text = (
                    "TAX INVOICE   INV-123\n"
                    "Issuer Name\n"
                    "Invoice Number: INV-123\n"
                    f"{qualifier}"
                )
                self.assertEqual(engine.document_title(text), "invoice")

    def test_title_decision_precedes_lower_text_score(self):
        labels = ("invoice", "others")
        final = {"others": 0.9, "invoice": 0.1}
        matched = {label: {} for label in labels}
        text_scores = {"invoice": 0.2, "others": 0.1}

        label, _, _, _ = engine.decide(
            final,
            matched,
            DEFAULT_CONFIG,
            text_scores=text_scores,
            title_label="invoice",
        )

        self.assertEqual(label, "invoice")


if __name__ == "__main__":
    unittest.main()
