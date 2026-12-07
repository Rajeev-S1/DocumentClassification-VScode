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
_INVOICE_COMPLETION_RE = re.compile(
    r"\b(?:grand\s+total|total\s+amount|total\s+due|amount\s+due|net\s+payable|"
    r"balance\s+due|total\s+of\s+items)\b",
    re.IGNORECASE,
)
_CUSTOMER_LABEL_RE = re.compile(
    r"^\s*(?:bill\s*to|sold\s*to|customer(?:\s*name)?)\s*[:\-]?\s*(.{0,100})$",
    re.IGNORECASE,
)
_NAME_RE = re.compile(
    r"^\s*(?:account\s+holder(?:\s+name)?|account\s+name|holder\s+name|"
    r"name\s+of\s+(?:the\s+)?(?:account\s+)?holder|name)\s*[:\-]\s*(.{2,80})$",
    re.IGNORECASE,
)
_INVOICE_CONTINUATION_DEFAULTS = {
    "minimum_header_terms": 2,
    "minimum_header_similarity": 0.5,
    "minimum_missing_id_signals": 2,
    "table_edge_margin": 0.08,
    "table_width_tolerance": 0.06,
    "column_alignment_tolerance": 0.05,
    "minimum_customer_chars": 4,
}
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


def _invoice_settings(settings):
    return {**_INVOICE_CONTINUATION_DEFAULTS, **(settings or {})}


def _invoice_customer(text, minimum_chars):
    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = _CUSTOMER_LABEL_RE.match(line)
        if not match:
            continue
        value = match.group(1).strip(" :-")
        if not value and index + 1 < len(lines):
            candidate = lines[index + 1].strip()
            if candidate and not re.match(r"^[A-Z][A-Z .]+[:#]", candidate, re.IGNORECASE):
                value = candidate
        value = normalize_text(value)
        if len(re.sub(r"[^a-z0-9]", "", value)) >= minimum_chars:
            return value
    return None


def _invoice_header_terms(text):
    return _table_header_terms(text)


def _invoice_header_similarity(text_a, text_b, settings):
    terms_a = _invoice_header_terms(text_a)
    terms_b = _invoice_header_terms(text_b)
    minimum_terms = settings["minimum_header_terms"]
    if len(terms_a) < minimum_terms or len(terms_b) < minimum_terms:
        return 0.0
    return len(terms_a & terms_b) / len(terms_a | terms_b)


def _table_blocks(page):
    valid = []
    for block in page.get("blocks", []):
        bbox = block.get("bbox")
        if block.get("type") != "table" or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x0, y0, x1, y1 = map(float, bbox)
        except (TypeError, ValueError):
            continue
        if x1 > x0 and y1 > y0:
            valid.append((block, (x0, y0, x1, y1)))
    return valid


def _structural_table_signals(previous, current, settings):
    tables_a, tables_b = _table_blocks(previous), _table_blocks(current)
    if not tables_a or not tables_b:
        return {}
    table_a = max(tables_a, key=lambda item: item[1][3])
    table_b = min(tables_b, key=lambda item: item[1][1])
    _, bbox_a = table_a
    _, bbox_b = table_b
    signals = {}

    height_a, height_b = previous.get("page_height"), current.get("page_height")
    edge_margin = settings["table_edge_margin"]
    if (
        isinstance(height_a, (int, float)) and height_a > 0
        and isinstance(height_b, (int, float)) and height_b > 0
    ):
        signals["table_at_page_edges"] = (
            bbox_a[3] >= height_a * (1 - edge_margin)
            and bbox_b[1] <= height_b * edge_margin
        )

    width_a, width_b = previous.get("page_width"), current.get("page_width")
    if (
        isinstance(width_a, (int, float)) and width_a > 0
        and isinstance(width_b, (int, float)) and width_b > 0
    ):
        relative_width_a = (bbox_a[2] - bbox_a[0]) / width_a
        relative_width_b = (bbox_b[2] - bbox_b[0]) / width_b
        signals["table_width_matches"] = (
            abs(relative_width_a - relative_width_b)
            <= settings["table_width_tolerance"]
        )

    columns_a = table_a[0].get("columns")
    columns_b = table_b[0].get("columns")
    if (
        isinstance(columns_a, (list, tuple)) and isinstance(columns_b, (list, tuple))
        and len(columns_a) >= 3 and len(columns_a) == len(columns_b)
    ):
        span_a, span_b = bbox_a[2] - bbox_a[0], bbox_b[2] - bbox_b[0]
        try:
            normalized_a = [(float(value) - bbox_a[0]) / span_a for value in columns_a]
            normalized_b = [(float(value) - bbox_b[0]) / span_b for value in columns_b]
        except (TypeError, ValueError, ZeroDivisionError):
            pass
        else:
            tolerance = settings["column_alignment_tolerance"]
            signals["column_alignment_matches"] = all(
                abs(value_a - value_b) <= tolerance
                for value_a, value_b in zip(normalized_a, normalized_b)
            )
    return signals


def _invoice_complete(text):
    return bool(has_grand_total(text) or _INVOICE_COMPLETION_RE.search(text))


def _invoice_continues(previous, current, text_a, text_b, settings=None):
    settings = _invoice_settings(settings)
    id_a, id_b = _identifier("invoice", text_a), _identifier("invoice", text_b)
    if id_a and id_b:
        if not fuzzy_equal(id_a, id_b):
            return False
    elif id_b and not id_a:
        return False

    page_a = extract_page_numbering(text_a)
    page_b = extract_page_numbering(text_b)
    sequential_pages = bool(
        page_a and page_b and page_a[1] == page_b[1]
        and page_b[0] == page_a[0] + 1
    )
    numbering_reset = bool(page_b and page_b[0] == 1 and not sequential_pages)
    if numbering_reset or _invoice_complete(text_a):
        return False

    continued = _has_continuation_marker(text_a, text_b)
    next_has_invoice_heading = document_title(text_b) == "invoice"
    if next_has_invoice_heading and not continued:
        return False

    customer_a = _invoice_customer(text_a, settings["minimum_customer_chars"])
    customer_b = _invoice_customer(text_b, settings["minimum_customer_chars"])
    if customer_a and customer_b and customer_a != customer_b:
        return False
    same_customer = bool(customer_a and customer_b and customer_a == customer_b)

    if id_a and id_b:
        return True

    header_similarity = _invoice_header_similarity(text_a, text_b, settings)
    header_matches = header_similarity >= settings["minimum_header_similarity"]
    structure = _structural_table_signals(previous, current, settings)
    table_edge_match = structure.get("table_at_page_edges", False)
    table_width_match = structure.get("table_width_matches", False)
    column_match = structure.get("column_alignment_matches", False)

    support_signals = sum((
        sequential_pages,
        continued,
        same_customer,
        header_matches,
        table_edge_match,
        table_width_match,
        column_match,
    ))
    independent_continuation_evidence = sequential_pages or continued or same_customer
    return (
        support_signals >= settings["minimum_missing_id_signals"]
        and independent_continuation_evidence
    )


def _has_explicit_continuation(label, text_a, text_b, previous=None, current=None, settings=None):
    id_a, id_b = _identifier(label, text_a), _identifier(label, text_b)
    if label == "invoice":
        return _invoice_continues(previous or {}, current or {}, text_a, text_b, settings)
    if id_a and id_b:
        if id_a != id_b:
            return False
        return True

    if label == "aadhaar" and _aadhaar_back_side(text_b):
        same_id = bool(id_a and id_b and id_a == id_b)
        name_a, name_b = _named_values(text_a)["name"], _named_values(text_b)["name"]
        if same_id or (name_a and name_a == name_b):
            return True

    if _page_number_continues(text_a, text_b) or _has_continuation_marker(text_a, text_b):
        return True

    return False


def _table_header_terms(text):
    return {word.lower() for word in _TABLE_WORD_RE.findall(text)} & _TABLE_TERMS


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


def inherit_continuation_types(results, invoice_settings=None):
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
        if not _has_explicit_continuation(
            label, text_a, text_b, previous, current, invoice_settings
        ):
            continue

        current["label"] = label
        current["continuation_inherited"] = True
    return results


def _continues(previous, current, invoice_settings=None):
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
    return _has_explicit_continuation(
        label, text_a, text_b, previous, current, invoice_settings
    )


def segment_pages(results, invoice_settings=None):
    """Return 0-based contiguous page groups, splitting on uncertain boundaries."""
    if not results:
        return []
    groups = [[0]]
    for index in range(1, len(results)):
        if results[index].get("continuation_inherited") and results[index - 1].get("label") == results[index].get("label"):
            groups[-1].append(index)
        elif _continues(results[index - 1], results[index], invoice_settings):
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups
