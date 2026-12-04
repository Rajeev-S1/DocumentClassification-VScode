"""Conservative page-boundary detection using classifier OCR results."""
import re

from page_stream_segmentation import (
    CONTINUED_PATTERN,
    extract_invoice_number,
    extract_page_numbering,
    fuzzy_equal,
    has_grand_total,
)
from .engine import document_title, normalize_text


_IDENTIFIER_PATTERNS = {
    "credit_note": (r"\bcredit\s*(?:note|memo)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "debit_note": (r"\bdebit\s*(?:note|memo)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "receipt": (r"\b(?:receipt|payment receipt)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "purchase_order": (r"\b(?:purchase\s*order|p\.?\s*o\.?|po)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "quotation": (r"\b(?:quotation|quote)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "vendor_agreement": (r"\b(?:agreement|contract)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "aadhaar": (r"\b(?:aadhaar|aadhar)\s*(?:number|no\.?|#)?\s*[:#\-]?\s*([0-9][0-9 ]{8,14}[0-9])",),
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

_TABLE_TERMS = {
    "item", "items", "description", "particulars", "qty", "quantity", "unit",
    "rate", "price", "amount", "tax", "hsn", "debit", "credit", "balance",
    "date", "transaction", "reference",
}
_TABLE_WORD_RE = re.compile(r"[a-z]+", re.IGNORECASE)
_TERMINAL_RE = re.compile(
    r"\b(?:grand\s+total|total\s+due|amount\s+due|net\s+payable|balance\s+due|closing\s+balance|"
    r"received\s+by|authorized\s+signatory|authorised\s+signatory|end\s+of\s+statement)\b",
    re.IGNORECASE,
)
_NAME_RE = re.compile(
    r"^\s*(?:account\s+holder(?:\s+name)?|account\s+name|holder\s+name|"
    r"name\s+of\s+(?:the\s+)?(?:account\s+)?holder|name)\s*[:\-]\s*(.{2,80})$",
    re.IGNORECASE,
)
_BANK_NAME_RE = re.compile(r"^\s*(?:bank\s+name|name\s+of\s+bank|bank)\s*[:\-]\s*(.{2,80})$", re.IGNORECASE)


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
            identifier = re.sub(r"\s+", "", match.group(1)).upper()
            if label == "aadhaar" and (not identifier.isdigit() or len(identifier) != 12):
                continue
            return identifier
    return None


def _named_values(text):
    values = {"name": None, "bank_name": None}
    for line in text.splitlines():
        name_match = _NAME_RE.match(line)
        bank_match = _BANK_NAME_RE.match(line)
        if name_match and values["name"] is None:
            values["name"] = normalize_text(name_match.group(1))
        if bank_match and values["bank_name"] is None:
            values["bank_name"] = normalize_text(bank_match.group(1))
        elif (
            values["bank_name"] is None
            and re.search(r"\bbank\b", line, re.IGNORECASE)
            and not re.search(r"\b(?:statement|account|branch|ifsc)\b", line, re.IGNORECASE)
        ):
            values["bank_name"] = normalize_text(line)
    return values


def _identity_conflict(label, text_a, text_b):
    identity_a, identity_b = _named_values(text_a), _named_values(text_b)
    if identity_a["name"] and identity_b["name"] and identity_a["name"] != identity_b["name"]:
        return True
    return (
        label == "bank_statement"
        and identity_a["bank_name"] and identity_b["bank_name"]
        and identity_a["bank_name"] != identity_b["bank_name"]
    )


def _aadhaar_back_side(text):
    return bool(re.search(r"\b(?:address|vid|virtual id|address details)\b", text, re.IGNORECASE))


def _has_continuation_marker(text_a, text_b):
    opening_lines = "\n".join(text_b.splitlines()[:5])
    closing_lines = "\n".join(text_a.splitlines()[-3:])
    return bool(
        re.search(CONTINUED_PATTERN, opening_lines, re.IGNORECASE)
        or re.search(CONTINUED_PATTERN, closing_lines, re.IGNORECASE)
    )


def _has_explicit_continuation(label, text_a, text_b):
    id_a, id_b = _identifier(label, text_a), _identifier(label, text_b)
    if id_a and id_b:
        if not (fuzzy_equal(id_a, id_b) if label == "invoice" else id_a == id_b):
            return False
        return True

    if label == "aadhaar" and _aadhaar_back_side(text_b):
        same_id = bool(id_a and id_b and id_a == id_b)
        name_a, name_b = _named_values(text_a)["name"], _named_values(text_b)["name"]
        if same_id or (name_a and name_a == name_b):
            return True

    if _page_number_continues(text_a, text_b) or _has_continuation_marker(text_a, text_b):
        return True

    if label == "invoice" and not _has_any_document_heading(text_b):
        terms_a = _table_header_terms(text_a)
        terms_b = _table_header_terms("\n".join(text_b.splitlines()[:10]))
        table_evidence = len(terms_a) >= 3 and (
            len(terms_a & terms_b) >= 2 or (id_a and len(terms_b) >= 2)
        )
        previous_complete = has_grand_total(text_a) or bool(_TERMINAL_RE.search(text_a))
        return table_evidence and not previous_complete
    return False


def _table_header_terms(text):
    return {word.lower() for word in _TABLE_WORD_RE.findall(text)} & _TABLE_TERMS


def _table_continues(text_a, text_b):
    terms_a = _table_header_terms(text_a)
    terms_b = _table_header_terms("\n".join(text_b.splitlines()[:10]))
    return len(terms_a & terms_b) >= 2 and len(terms_a) >= 3


def _has_any_document_heading(text):
    return document_title(text) is not None


def _page_number_continues(text_a, text_b):
    number_a = extract_page_numbering(text_a)
    number_b = extract_page_numbering(text_b)
    return bool(
        number_a and number_b
        and number_a[1] == number_b[1]
        and number_b[0] == number_a[0] + 1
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

        label = previous["label"]
        if _identity_conflict(label, text_a, text_b):
            continue
        id_a, id_b = _identifier(label, text_a), _identifier(label, text_b)
        if id_a and id_b and not (fuzzy_equal(id_a, id_b) if label == "invoice" else id_a == id_b):
            continue
        if not _has_explicit_continuation(label, text_a, text_b):
            continue

        current["label"] = label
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

    if _identity_conflict(label, text_a, text_b):
        return False
    id_a, id_b = _identifier(label, text_a), _identifier(label, text_b)
    if id_a and id_b and not (fuzzy_equal(id_a, id_b) if label == "invoice" else id_a == id_b):
        return False
    return _has_explicit_continuation(label, text_a, text_b)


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
