"""Conservative page-boundary detection using classifier OCR results."""
import re

from page_stream_segmentation import (
    CONTINUED_PATTERN,
    extract_invoice_number,
    extract_page_numbering,
    fuzzy_equal,
    has_grand_total,
    score_pair,
)
from .engine import document_title


_IDENTIFIER_PATTERNS = {
    "credit_note": (r"\bcredit\s*(?:note|memo)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "debit_note": (r"\bdebit\s*(?:note|memo)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "receipt": (r"\b(?:receipt|payment receipt)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "purchase_order": (r"\b(?:purchase order|p\.?\s*o\.?)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "quotation": (r"\b(?:quotation|quote)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "vendor_agreement": (r"\b(?:agreement|contract)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "aadhaar": (r"\b(?:aadhaar|aadhar)\s*(?:number|no\.?|#)?\s*[:#\-]?\s*([0-9][0-9\s]{10,13}[0-9])",),
    "pan": (r"\b(?:permanent account number|pan(?: card)?(?: number| no\.?)?)\s*[:#\-]?\s*([A-Z]{5}[0-9]{4}[A-Z])",),
    "passport": (r"\bpassport\s*(?:number|no\.?|#)?\s*[:#\-]?\s*([A-Z][A-Z0-9]{6,9})",),
    "driving_licence": (r"\b(?:driving )?licen[cs]e\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{4,})",),
    "bank_statement": (r"\baccount\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]{3,})",),
    "cancelled_cheque": (r"\bcheque\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]{2,})",),
    "delivery_challan": (r"\b(?:delivery )?challan\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "eway_bill": (r"\b(?:e[\s-]?way bill|ewb)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]{3,})",),
    "lorry_receipt": (r"\b(?:lorry receipt|lr|consignment note)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "address_proof": (r"\b(?:consumer|customer|account)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]{3,})",),
    "payment_proof": (r"\b(?:transaction|utr|reference)\s*(?:id|number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]{3,})",),
    "declaration": (r"\b(?:declaration|reference)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
}

_START_PATTERNS = {
    "invoice": r"\b(?:tax\s+invoice|invoice(?:\s*(?:number|no\.?|#))?)\b",
    "credit_note": r"\bcredit\s*(?:note|memo)\b",
    "debit_note": r"\bdebit\s*(?:note|memo)\b",
    "receipt": r"\b(?:payment\s+)?receipt\b",
    "purchase_order": r"\b(?:purchase\s+order|po\s*#)\b",
    "quotation": r"\b(?:quotation|quote)\b",
    "vendor_agreement": r"\b(?:vendor|supplier|service)?\s*(?:agreement|contract)\b",
    "aadhaar": r"\b(?:aadhaar|aadhar)\b",
    "pan": r"\b(?:permanent account number|pan card)\b",
    "passport": r"\bpassport\b",
    "driving_licence": r"\bdriving licen[cs]e\b",
    "bank_statement": r"\b(?:bank statement|statement of account|account statement)\b",
    "cancelled_cheque": r"\b(?:cancelled|canceled)?\s*cheque\b",
    "delivery_challan": r"\b(?:delivery challan|delivery note)\b",
    "eway_bill": r"\b(?:e[\s-]?way bill|ewaybill|ewb)\b",
    "lorry_receipt": r"\b(?:lorry receipt|consignment note)\b",
    "address_proof": r"\b(?:address proof|proof of address|utility bill|electricity bill|water bill)\b",
    "payment_proof": r"\b(?:payment confirmation|payment successful|transaction successful)\b",
    "declaration": r"\b(?:declaration|affidavit|undertaking)\b",
}

_TABLE_TERMS = {
    "item", "items", "description", "particulars", "qty", "quantity", "unit",
    "rate", "price", "amount", "tax", "hsn", "debit", "credit", "balance",
    "date", "transaction", "reference",
}
_TABLE_WORD_RE = re.compile(r"[a-z]+", re.IGNORECASE)
_TERMINAL_RE = re.compile(
    r"\b(?:grand\s+total|amount\s+due|net\s+payable|balance\s+due|closing\s+balance|"
    r"received\s+by|authorized\s+signatory|authorised\s+signatory|end\s+of\s+statement)\b",
    re.IGNORECASE,
)
_PAGE_START_RE = re.compile(r"^\s*(?:page\s*)?1\s*(?:of|/)\s*\d+\b", re.IGNORECASE)


def _text(page):
    text = page.get("ocr_text", "")
    if text:
        return str(text)
    lines = page.get("ocr_lines", [])
    return "\n".join(
        str(line.get("text", "")) if isinstance(line, dict) else str(line)
        for line in lines
    )


def _identifier(label, text):
    if label == "invoice":
        return extract_invoice_number(text)
    for pattern in _IDENTIFIER_PATTERNS.get(label, ()):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return re.sub(r"\s+", "", match.group(1)).upper()
    return None


def _table_header_terms(text):
    return {word.lower() for word in _TABLE_WORD_RE.findall(text)} & _TABLE_TERMS


def _table_continues(text_a, text_b):
    terms_a = _table_header_terms(text_a)
    terms_b = _table_header_terms("\n".join(text_b.splitlines()[:10]))
    return len(terms_a & terms_b) >= 2 and len(terms_a) >= 3


def _has_start_cue(label, text):
    pattern = _START_PATTERNS.get(label)
    return bool(pattern and re.search(pattern, text, re.IGNORECASE))


def _starts_with_document_heading(label, text):
    opening_lines = "\n".join(text.splitlines()[:6])
    return document_title(opening_lines) is not None or _has_start_cue(label, opening_lines)


def _has_any_document_heading(text):
    if document_title(text):
        return True
    opening_lines = "\n".join(text.splitlines()[:8])
    return any(re.search(pattern, opening_lines, re.IGNORECASE) for pattern in _START_PATTERNS.values())


def _page_number_continues(text_a, text_b):
    number_a = extract_page_numbering(text_a)
    number_b = extract_page_numbering(text_b)
    return bool(
        number_a and number_b
        and number_a[1] == number_b[1]
        and number_b[0] == number_a[0] + 1
    )


def _page_number_only(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and len(lines) <= 3 and all(
        re.fullmatch(r"(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?", line, re.IGNORECASE)
        for line in lines
    )


def inherit_continuation_types(results):
    """Inherit the prior type only for weak pages with continuation evidence."""
    for index in range(1, len(results)):
        previous, current = results[index - 1], results[index]
        if previous.get("label") in ("BLANK_PAGE", "UNKNOWN", "ERROR"):
            continue
        if current.get("label") in ("BLANK_PAGE", "ERROR"):
            continue

        text_a, text_b = _text(previous), _text(current)
        if not text_b.strip() or _has_any_document_heading(text_b):
            continue
        if max((current.get("ocr_scores") or {}).values(), default=0.0) >= 0.70:
            continue

        id_a, id_b = _identifier(previous["label"], text_a), _identifier(current["label"], text_b)
        if previous["label"] == current["label"] and id_a and id_b and id_a != id_b:
            continue
        opening_lines = "\n".join(text_b.splitlines()[:5])
        closing_lines = "\n".join(text_a.splitlines()[-3:])
        has_continuation_marker = bool(
            re.search(CONTINUED_PATTERN, opening_lines, re.IGNORECASE)
            or re.search(CONTINUED_PATTERN, closing_lines, re.IGNORECASE)
        )
        if not (
            _page_number_only(text_b)
            or _page_number_continues(text_a, text_b)
            or has_continuation_marker
            or _table_continues(text_a, text_b)
        ):
            continue

        current["label"] = previous["label"]
        current["continuation_inherited"] = True
    return results


def _continues(previous, current):
    label = previous.get("label")
    if label != current.get("label") or label in ("BLANK_PAGE", "UNKNOWN", "ERROR"):
        return False
    if previous.get("status") == "ERROR" or current.get("status") == "ERROR":
        return False

    text_a, text_b = _text(previous), _text(current)
    if not text_a.strip() or not text_b.strip():
        return False

    id_a, id_b = _identifier(label, text_a), _identifier(label, text_b)
    same_id = bool(id_a and id_b and (
        fuzzy_equal(id_a, id_b) if label == "invoice" else id_a == id_b
    ))
    if id_a and id_b and not same_id:
        return False
    if same_id:
        return True

    if _PAGE_START_RE.search(text_b) or (
        (number_a := extract_page_numbering(text_a)) is not None
        and (number_b := extract_page_numbering(text_b)) is not None
        and number_b[0] <= number_a[0]
    ):
        return False
    if _page_number_continues(text_a, text_b):
        return True

    if label == "invoice":
        legacy = score_pair({"text": text_a}, {"text": text_b})
        if legacy.get("decision") == "continuation" and legacy.get("decided_by") == "override":
            return True

    if _starts_with_document_heading(label, text_b):
        return False

    # A new document's title after a completed previous page outweighs loose
    # OCR similarities such as a repeated customer name or table headings.
    previous_complete = has_grand_total(text_a) or bool(_TERMINAL_RE.search(text_a))
    if previous_complete and _has_start_cue(label, text_b):
        return False

    opening_lines = "\n".join(text_b.splitlines()[:5])
    continued = bool(re.search(CONTINUED_PATTERN, opening_lines, re.IGNORECASE))
    if not continued:
        closing_lines = "\n".join(text_a.splitlines()[-3:])
        continued = bool(re.search(CONTINUED_PATTERN, closing_lines, re.IGNORECASE))
    if continued:
        return True
    if _table_continues(text_a, text_b):
        return True
    return not previous_complete and not _has_any_document_heading(text_b)


def segment_pages(results):
    """Return 0-based contiguous page groups, splitting on uncertain boundaries."""
    if not results:
        return []
    groups = [[0]]
    for index in range(1, len(results)):
        if results[index].get("continuation_inherited") and results[index - 1].get("label") == results[index].get("label"):
            groups[-1].append(index)
        elif _continues(results[index - 1], results[index]):
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups
