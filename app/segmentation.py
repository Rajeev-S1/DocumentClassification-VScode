"""Conservative page-boundary detection using classifier OCR results."""
import datetime
import re

from page_stream_segmentation import (
    INVOICE_NO_PATTERNS,
    extract_invoice_number,
    extract_page_numbering,
    fuzzy_equal,
    has_grand_total,
)
from .categories import DOCUMENT_TITLES
from .engine import document_title, normalize_text


_CONTINUATION_ON_PAGE_RE = re.compile(
    r"\bcontinued\s+(?:on|from)\s+(?:(?:the\s+)?next\s+)?page(?:\s+\d+)?\b",
    re.IGNORECASE,
)
_STANDALONE_CONTINUED_RE = re.compile(
    r"(?im)^\s*(?:continued|contd\.?|cont'd)\s*[.:…]*$"
)
_DATE_TEXT_PATTERN = r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}"
_TRANSACTION_DATE_RE = re.compile(r"^\s*(" + _DATE_TEXT_PATTERN + r")\b")
_CLAUSE_NUMBER_RE = re.compile(r"^\s*(\d{1,3})\.\s+[A-Z]", re.MULTILINE)


_IDENTIFIER_PATTERNS = {
    "credit_note": (r"\bcredit\s*(?:note|memo)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "debit_note": (r"\bdebit\s*(?:note|memo)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "receipt": (r"\b(?:receipt|payment receipt)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "purchase_order": (r"\b(?:purchase\s*order|p\.?\s*o\.?|po)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "quotation": (r"\b(?:quotation|quote)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "vendor_agreement": (r"\b(?:agreement|contract)\s*(?:reference|number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "aadhaar": (r"\b(?:aadhaar|aadhar)\s*(?:number|no\.?|#)?\s*[:#\-]?\s*([0-9][0-9 ]{8,14}[0-9])",),
    "pan": (r"\b(?:permanent account number|pan(?: card)?(?: number| no\.?)?)\s*[:#\-]?\s*([A-Z]{5}[0-9]{4}[A-Z])",),
    "passport": (r"\bpassport\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z][A-Z0-9]{6,9})",),
    "driving_licence": (r"\b(?:driving )?licen[cs]e\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{4,})",),
    "bank_statement": (
        r"\b(?:account|a\s*/\s*c)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]{3,})",
    ),
    "cancelled_cheque": (r"\bcheque\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]{2,})",),
    "delivery_challan": (r"\b(?:delivery )?challan\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "eway_bill": (r"\b(?:e[\s-]?way bill|ewb)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]{3,})",),
    "lorry_receipt": (r"\b(?:lorry receipt|lr|consignment note)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "address_proof": (
        r"\b(?:consumer|customer|account|a\s*/\s*c)\s*(?:number|no\.?|id|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{3,})",
    ),
    "payment_proof": (r"\b(?:transaction|utr|reference)\s*(?:id|number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]{3,})",),
    "declaration": (r"\b(?:declaration|reference|ref)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",),
    "others": (
        r"\b(?:document|reference|ref|report|circular)\s*(?:number|no\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",
    ),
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
_INVOICE_LABELLED_ID_RE = (
    r"\b(?:(?:tax\s+)?invoice|bill)\s*(?:number\b|no\b\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9./\-]{2,})",
)
_PARTY_SEPARATOR = r"(?:[ \t]*:[ \t]*|[ \t]*[-\u2013\u2014][ \t]*|[ \t]{2,})"
_PARTY_CAPTION_VALUE_RE = re.compile(
    r"\b(?:signature|stamp|seal|acceptance|approved|authori[sz]ed|receiver|prepared)\b",
    re.IGNORECASE,
)
_COPY_MARKER_RE = re.compile(
    r"^\s*(?:(?:original|duplicate|triplicate|quadruplicate)"
    r"(?:\s+(?:for|copy)\b.*)?|(?:customer|office|transporter)\s+copy)\s*$",
    re.IGNORECASE,
)
_CUSTOMER_LABEL_RE = re.compile(
    r"^\s*(?:bill\s*to|billed\s*to|sold\s*to|issued\s*to|customer(?:\s*name)?)"
    + _PARTY_SEPARATOR
    + r"(.{0,100})$",
    re.IGNORECASE,
)
_NAME_RE = re.compile(
    r"^\s*(?:consumer\s+name|customer\s+name|account\s+holder(?:\s+name)?|account\s+name|holder\s+name|"
    r"name\s+of\s+(?:the\s+)?(?:account\s+)?holder|billed\s+to|issued\s+to|bill\s+to|sold\s+to|"
    r"buyer|consumer|customer|name(?!\s+of\s+(?:father|mother|spouse|guardian)\b))"
    + _PARTY_SEPARATOR
    + r"(.{2,100})$",
    re.IGNORECASE,
)
_INVOICE_CONTINUATION_DEFAULTS = {
    "minimum_header_terms": 2,
    "minimum_header_similarity": 0.5,
    "table_edge_margin": 0.08,
    "table_width_tolerance": 0.06,
    "column_alignment_tolerance": 0.05,
    "minimum_customer_chars": 4,
}
_MIXED_DOCUMENT_DEFAULTS = {
    "minimum_distinct_identifiers": 2,
    "minimum_distinct_person_names": 2,
    "minimum_name_characters": 4,
}
_PERSON_IDENTITY_LABELS = {"aadhaar", "pan", "passport", "driving_licence"}
_BANK_NAME_RE = re.compile(r"^\s*(?:bank\s+name|name\s+of\s+bank|bank)\s*[:\-]\s*(.{2,80})$", re.IGNORECASE)
_HEADER_VALUE_PATTERNS = {
    "customer": re.compile(
        r"^\s*(?:bill\s*to|billed\s*to|sold\s*to|issued\s*to|customer(?:\s+name)?|"
        r"consumer(?:\s+name)?|account\s+holder(?:\s+name)?|account\s+name|holder\s+name|buyer|"
        r"name(?!\s+of\s+(?:father|mother|spouse|guardian)\b))"
        + _PARTY_SEPARATOR
        + r"(.{2,100})$",
        re.IGNORECASE,
    ),
    "vendor": re.compile(
        r"^\s*(?:vendor(?:\s+name)?|supplier(?:\s+name)?|seller)"
        + _PARTY_SEPARATOR
        + r"(.{2,100})$",
        re.IGNORECASE,
    ),
    "invoice_date": re.compile(
        r"^\s*(?:invoice\s+date|date\s+of\s+invoice|bill\s+date)\s*(?::\s*|[-\u2013\u2014]\s*|\s+)(.{2,80})$",
        re.IGNORECASE,
    ),
    "statement_period": re.compile(
        r"^\s*(?:statement\s+period|period|billing\s+period)\s*(?::\s*|[-\u2013\u2014]\s*|\s+)(.{2,80})$",
        re.IGNORECASE,
    ),
}
_DOCUMENT_HEADER_ID_PATTERNS = {
    "invoice": re.compile(
        r"\b(?:(?:tax\s+)?invoice|bill)\s*(?:number\b|no\b\.?|#)\s*(?:[:#\-]\s*|\s+)"
        r"([A-Z0-9][A-Z0-9./\-]{2,})",
        re.IGNORECASE,
    ),
    "account": re.compile(
        r"\b(?:account|a\s*/\s*c)\s*(?:number\b|no\b\.?|id\b|#)\s*(?:[:#\-]\s*|\s+)"
        r"([A-Z0-9][A-Z0-9./\-]{2,})",
        re.IGNORECASE,
    ),
    "consumer": re.compile(
        r"\bconsumer\s*(?:number\b|no\b\.?|id\b|#)\s*(?:[:#\-]\s*|\s+)"
        r"([A-Z0-9][A-Z0-9./\-]{2,})",
        re.IGNORECASE,
    ),
    "customer": re.compile(
        r"\bcustomer\s*(?:number\b|no\b\.?|id\b|#)\s*(?:[:#\-]\s*|\s+)"
        r"([A-Z0-9][A-Z0-9./\-]{2,})",
        re.IGNORECASE,
    ),
    "document": re.compile(
        r"\b(?:document|certificate|circular|report|receipt)\s*(?:number\b|no\b\.?|id\b|#)\s*"
        r"(?:[:#\-]\s*|\s+)([A-Z0-9][A-Z0-9./\-]{2,})",
        re.IGNORECASE,
    ),
}
_TITLE_HEADING_WORDS = {
    word
    for phrases in DOCUMENT_TITLES.values()
    for phrase in phrases
    for word in normalize_text(phrase).split()
}
_TITLE_CONNECTORS = {
    "a", "and", "by", "for", "from", "in", "of", "on", "the", "to", "with",
}


def _is_valid_document_identifier(value):
    normalized = re.sub(r"[^A-Z0-9]", "", value.upper())
    return bool(
        re.search(r"\d", normalized)
        and normalized not in {"INVOICE", "NO", "NUMBER", "DATE", "AMOUNT", "ID", "BILL"}
    )


def _invoice_table_header_index(lines):
    for index, line in enumerate(lines[:12]):
        normalized = normalize_text(line)
        if (
            re.search(r"\binvoice\s+(?:no|number)\b", normalized)
            and re.search(r"\binvoice\s+date\b", normalized)
            and re.search(r"\binvoice\s+amount\b", normalized)
        ):
            return index
    return None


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
        lines = text.splitlines()
        table_header_index = _invoice_table_header_index(lines)
        if table_header_index is not None:
            text = "\n".join(lines[:table_header_index])
        identifier = extract_invoice_number(text)
        return identifier if identifier and _is_valid_document_identifier(identifier) else None
    for pattern in _IDENTIFIER_PATTERNS.get(label, ()):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            identifier = re.sub(r"\s+", "", match.group(1)).upper()
            if not _is_valid_document_identifier(identifier):
                continue
            if label == "aadhaar" and (not identifier.isdigit() or len(identifier) != 12):
                continue
            return identifier
    return None


def _distinct_identifiers(label, text):
    patterns = (
        (*_INVOICE_LABELLED_ID_RE, *INVOICE_NO_PATTERNS)
        if label == "invoice" else _IDENTIFIER_PATTERNS.get(label, ())
    )
    values = []
    lines = text.splitlines()
    table_header_index = _invoice_table_header_index(lines) if label == "invoice" else None
    for index, line in enumerate(lines):
        if table_header_index is not None and index >= table_header_index:
            continue
        if label == "invoice" and re.search(r"\b(?:original|against)\s+invoice\b", line, re.IGNORECASE):
            continue
        for pattern in patterns:
            for match in re.finditer(pattern, line, re.IGNORECASE):
                identifier = re.sub(r"\s+", "", match.group(1)).upper()
                if not _is_valid_document_identifier(identifier):
                    continue
                if label == "aadhaar" and (not identifier.isdigit() or len(identifier) != 12):
                    continue
                if not any(
                    fuzzy_equal(identifier, existing) if label == "invoice" else identifier == existing
                    for existing in values
                ):
                    values.append(identifier)
    if label == "invoice":
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                if (
                    table_header_index is not None
                    and text.count("\n", 0, match.start()) >= table_header_index
                ):
                    continue
                context = text[max(0, match.start() - 40):match.end()]
                if re.search(r"\b(?:original|against)\s+invoice\b", context, re.IGNORECASE):
                    continue
                identifier = re.sub(r"\s+", "", match.group(1)).upper()
                if not _is_valid_document_identifier(identifier):
                    continue
                if not any(fuzzy_equal(identifier, existing) for existing in values):
                    values.append(identifier)
        if document_title(text) == "invoice":
            for line in text.splitlines()[:8]:
                match = re.match(
                    r"^\s*no\b\.?\s*(?:[:#\-]\s*)?([A-Z0-9][A-Z0-9./\-]{2,})",
                    line,
                    re.IGNORECASE,
                )
                if match:
                    identifier = re.sub(r"\s+", "", match.group(1)).upper()
                    if not _is_valid_document_identifier(identifier):
                        continue
                    if not any(fuzzy_equal(identifier, existing) for existing in values):
                        values.append(identifier)
    return values


def _is_valid_party_value(value):
    value = value.strip()
    return (
        len(value) >= 3
        and re.search(r"[A-Za-z]", value) is not None
        and _PARTY_CAPTION_VALUE_RE.search(value) is None
    )


def _distinct_person_names(text, minimum_characters):
    values = []
    for line in text.splitlines():
        match = _NAME_RE.match(line)
        if not match:
            continue
        name = normalize_text(match.group(1))
        if (
            not _is_valid_party_value(name)
            or len(re.sub(r"[^a-z0-9]", "", name)) < minimum_characters
        ):
            continue
        if name not in values:
            values.append(name)
    return values


def mark_mixed_document_pages(results, settings=None):
    """Mark a classified page UNKNOWN when its own text identifies multiple documents."""
    settings = {**_MIXED_DOCUMENT_DEFAULTS, **(settings or {})}
    for result in results:
        label = result.get("label")
        if label in ("UNKNOWN", "ERROR", "BLANK_PAGE") or result.get("status") == "ERROR":
            continue
        text = _text(result)
        identifiers = _distinct_identifiers(label, text)
        person_names = (
            _distinct_person_names(text, settings["minimum_name_characters"])
            if label in _PERSON_IDENTITY_LABELS else []
        )
        has_identifier_conflict = len(identifiers) >= settings["minimum_distinct_identifiers"]
        has_person_conflict = len(person_names) >= settings["minimum_distinct_person_names"]
        if not (has_identifier_conflict or has_person_conflict):
            continue

        identity_count = max(len(identifiers), len(person_names))
        result.update(
            label="UNKNOWN",
            status="LOW EVIDENCE",
            evidence_score=0.0,
            reason=f"Multiple distinct {label.replace('_', ' ')} identities found on one page.",
            mixed_document_conflict=True,
            mixed_document_identity_count=identity_count,
        )
    return results


def _named_values(text):
    values = {"name": None, "bank_name": None}
    for line in text.splitlines():
        name_match = _NAME_RE.match(line)
        bank_match = _BANK_NAME_RE.match(line)
        bank_line = re.sub(
            r"\bpage\s+\d+\s+(?:of|/)\s+\d+\b", "", line, flags=re.IGNORECASE
        )
        if name_match and values["name"] is None:
            name = normalize_text(name_match.group(1))
            if _is_valid_party_value(name):
                values["name"] = name
        if bank_match and values["bank_name"] is None:
            values["bank_name"] = normalize_text(bank_match.group(1))
        elif (
            values["bank_name"] is None
            and re.search(r"\bbank\b", bank_line, re.IGNORECASE)
            and not re.search(r"\d", bank_line)
            and not re.search(r"\b(?:statement|account|branch|ifsc)\b", bank_line, re.IGNORECASE)
        ):
            values["bank_name"] = normalize_text(bank_line)
    return values


def _top_organization_name(text):
    named = _named_values(text)
    if named["bank_name"]:
        return named["bank_name"]
    lines = [line.strip() for line in text.splitlines() if line.strip()][:8]
    for index, line in enumerate(lines):
        if (
            _COPY_MARKER_RE.match(line)
            or document_title(line) is not None
            or any(pattern.search(line) for pattern in _DOCUMENT_HEADER_ID_PATTERNS.values())
            or any(pattern.match(line) for pattern in _HEADER_VALUE_PATTERNS.values())
        ):
            continue
        if index == 0 and line.isupper() and not re.search(r"[:\d]", line):
            continue
        candidate = re.split(r"\s+-\s+", line, maxsplit=1)[0]
        candidate = re.split(r"\s+[A-Za-z][A-Za-z ]{1,24}:", candidate, maxsplit=1)[0]
        candidate = re.split(r",", candidate, maxsplit=1)[0].strip()
        candidate = re.split(r"\s{2,}", candidate, maxsplit=1)[0].strip()
        if re.search(r"[:\d]", candidate):
            continue
        styled_candidate = re.sub(r"(?<=-)[a-z]+", "", candidate)
        words = re.findall(r"[A-Za-z]+", styled_candidate)
        if (
            2 <= len(words) <= 10
            and all(
                word.isupper() or word[0].isupper()
                or word.lower() in _TITLE_CONNECTORS
                for word in words
            )
            and not (_TABLE_TERMS & {word.lower() for word in words})
        ):
            return normalize_text(candidate)
    return None


def _document_number_values(text):
    values = {}
    lines = [line for line in text.splitlines() if line.strip()][:12]
    invoice_table_header = _invoice_table_header_index(lines)
    for index, line in enumerate(lines):
        if invoice_table_header is not None and index >= invoice_table_header:
            continue
        for field, pattern in _DOCUMENT_HEADER_ID_PATTERNS.items():
            match = pattern.search(line)
            if match:
                identifier = re.sub(r"\s+", "", match.group(1)).upper()
                if _is_valid_document_identifier(identifier):
                    values.setdefault(field, set()).add(identifier)
    return values


def _party_value(text):
    return _header_values(text).get("customer") or _named_values(text)["name"]


def _has_header_block(text, label):
    lines = [line for line in text.splitlines() if line.strip()][:12]
    header_text = "\n".join(lines)
    has_number = bool(
        _document_number_values(header_text)
        or _distinct_identifiers(label, header_text)
    )
    has_date = any(
        re.match(
            r"^\s*(?:(?:invoice|bill|issue|value|effective|billing|statement)\s+)?"
            r"(?:date|period|effective\s+from)\s*(?::\s*|[-\u2013\u2014]\s*|\s+)\S",
            line,
            re.IGNORECASE,
        )
        for line in lines
    )
    has_party = bool(_party_value(header_text))
    has_organization = bool(_top_organization_name(header_text))
    return sum((has_number, has_date, has_party, has_organization)) >= 2


def _title_header_identity_conflict(anchor_text, current_text, label):
    if not _has_header_block(current_text, label):
        return False

    anchor_numbers = _document_number_values(anchor_text)
    current_numbers = _document_number_values(current_text)
    for field in anchor_numbers.keys() & current_numbers.keys():
        if not anchor_numbers[field] & current_numbers[field]:
            return True

    anchor_identifiers = _distinct_identifiers(label, anchor_text)
    current_identifiers = _distinct_identifiers(label, current_text)
    if anchor_identifiers and current_identifiers:
        same_identifier = any(
            fuzzy_equal(first, second) if label == "invoice" else first == second
            for first in anchor_identifiers
            for second in current_identifiers
        )
        if not same_identifier:
            return True

    anchor_party, current_party = _party_value(anchor_text), _party_value(current_text)
    if anchor_party and current_party and anchor_party != current_party:
        return True

    anchor_organization = _top_organization_name(anchor_text)
    current_organization = _top_organization_name(current_text)
    return bool(
        anchor_organization and current_organization
        and anchor_organization != current_organization
    )


def _unknown_title_heading(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()][:2]
    return any(document_title(line) == "others" for line in lines)


def _unknown_title_conflict(group, current):
    current_text = _text(current)
    if (
        not group
        or group[0].get("label") in ("BLANK_PAGE", "ERROR")
        or current.get("label") in ("BLANK_PAGE", "ERROR")
        or current.get("status") == "ERROR"
        or not _unknown_title_heading(current_text)
    ):
        return False

    anchor_text = _text(group[0])
    current_name = _named_values(current_text)["name"]
    anchor_name = _named_values(anchor_text)["name"]
    if current_name and anchor_name and current_name != anchor_name:
        return True

    current_organization = _top_organization_name(current_text)
    anchor_organization = _top_organization_name(anchor_text)
    if (
        current_organization
        and anchor_organization
        and current_organization != anchor_organization
    ):
        return True

    current_numbers = _document_number_values(current_text)
    anchor_numbers = _document_number_values(anchor_text)
    return any(
        not current_numbers[field] & anchor_numbers[field]
        for field in current_numbers.keys() & anchor_numbers.keys()
    )


def _identity_conflict(label, text_a, text_b):
    identity_a, identity_b = _named_values(text_a), _named_values(text_b)
    if identity_a["name"] and identity_b["name"] and identity_a["name"] != identity_b["name"]:
        return True
    if (
        label == "bank_statement"
        and identity_a["bank_name"] and identity_b["bank_name"]
        and identity_a["bank_name"] != identity_b["bank_name"]
    ):
        return True
    headers_a, headers_b = _header_values(text_a), _header_values(text_b)
    return any(
        headers_a[key] != headers_b[key]
        for key in headers_a.keys() & headers_b.keys()
    )


def _header_values(text):
    values = {}
    for line in text.splitlines():
        for field, pattern in _HEADER_VALUE_PATTERNS.items():
            match = pattern.match(line)
            if match:
                value = normalize_text(match.group(1))
                if (
                    value
                    and field not in values
                    and (field not in {"customer", "vendor"} or _is_valid_party_value(value))
                ):
                    values[field] = value
    return values


def _title_like_top_line(text):
    if document_title(text) is not None:
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()][:6]
    invoice_table_header = _invoice_table_header_index(lines)
    for index, line in enumerate(lines):
        if invoice_table_header is not None and index >= invoice_table_header:
            continue
        for segment in re.split(r"[ \t]{2,}", line):
            words = normalize_text(segment).split()
            if (
                2 <= len(words) <= 8
                and not re.search(r"[:\d]", segment)
                and (segment.isupper() or segment.istitle())
                and any(word in _TITLE_HEADING_WORDS for word in words)
                and not (_TITLE_CONNECTORS & set(words))
                and not (_TABLE_TERMS & set(words))
            ):
                return True
    return False


def _high_confidence_new_document(group_label, current, text):
    label = current.get("label")
    if (
        label == group_label
        or label in ("BLANK_PAGE", "UNKNOWN", "ERROR")
        or current.get("status") != "HIGH EVIDENCE"
    ):
        return False
    return _title_like_top_line(text) or bool(_distinct_identifiers(label, text))


def _aadhaar_back_side(text):
    return bool(re.search(r"\b(?:address|vid|virtual id|address details)\b", text, re.IGNORECASE))


def _has_continuation_marker(text_a, text_b):
    return any(
        pattern.search(text)
        for text in (text_a, text_b)
        for pattern in (_CONTINUATION_ON_PAGE_RE, _STANDALONE_CONTINUED_RE)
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
        if (
            _is_valid_party_value(value)
            and len(re.sub(r"[^a-z0-9]", "", value)) >= minimum_chars
        ):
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
    numbering_reset = bool(
        page_a and page_b and page_b[0] == 1
        and page_b != page_a and not sequential_pages
    )
    if numbering_reset or _invoice_complete(text_a):
        return False

    continued = _has_continuation_marker(text_a, text_b)
    next_has_invoice_heading = document_title(text_b) == "invoice"
    if next_has_invoice_heading and not continued:
        return False
    if continued:
        return True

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
    return support_signals >= 2 and independent_continuation_evidence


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

    if label == "bank_statement" and _bank_statement_continues(text_a, text_b):
        return True
    if label == "vendor_agreement" and _vendor_agreement_continues(text_a, text_b):
        return True
    if _page_number_continues(text_a, text_b) or _has_continuation_marker(text_a, text_b):
        return True

    return False


def _table_header_terms(text):
    return {word.lower() for word in _TABLE_WORD_RE.findall(text)} & _TABLE_TERMS


def _page_number_continues(text_a, text_b):
    number_a = extract_page_numbering(text_a)
    number_b = extract_page_numbering(text_b)
    return bool(
        number_a and number_b
        and number_a[1] == number_b[1]
        and number_b[0] == number_a[0] + 1
    )


def _parsed_date(value):
    for date_format in ("%d %b %Y", "%d %B %Y"):
        try:
            return datetime.datetime.strptime(value, date_format).date()
        except ValueError:
            continue
    return None


def _bank_identity(text):
    candidates = []
    for line in text.splitlines():
        bank_line = re.sub(
            r"\bpage\s+\d+\s+(?:of|/)\s+\d+\b", "", line, flags=re.IGNORECASE
        )
        normalized = normalize_text(bank_line)
        if "bank" not in normalized or re.search(r"\d", bank_line):
            continue
        identity = re.split(
            r"\b(?:statement|account|branch|ifsc|page)\b", normalized, maxsplit=1
        )[0].strip()
        if len(identity.split()) >= 3:
            candidates.append(identity)
    return max(set(candidates), key=candidates.count) if candidates else None


def _bank_period(text):
    explicit = re.search(
        r"\bperiod\s*:\s*(" + _DATE_TEXT_PATTERN + r")\s+to\s+(" + _DATE_TEXT_PATTERN + r")",
        text,
        re.IGNORECASE,
    )
    if explicit:
        start, end = (_parsed_date(value) for value in explicit.groups())
        if start and end:
            return start, end

    opening = re.search(
        r"\bopening\s+balance\s*\(\s*(" + _DATE_TEXT_PATTERN + r")",
        text,
        re.IGNORECASE,
    )
    closing = re.search(
        r"\bclosing\s+balance\s*\(\s*(" + _DATE_TEXT_PATTERN + r")",
        text,
        re.IGNORECASE,
    )
    if opening and closing:
        start, end = (_parsed_date(opening.group(1)), _parsed_date(closing.group(1)))
        if start and end:
            return start, end
    return None


def _bank_transaction_dates(text):
    dates = []
    for line in text.splitlines():
        match = _TRANSACTION_DATE_RE.match(line)
        if match:
            value = _parsed_date(match.group(1))
            if value:
                dates.append(value)
    return dates


def _bank_statement_continues(text_a, text_b):
    bank_a, bank_b = _bank_identity(text_a), _bank_identity(text_b)
    period_a, period_b = _bank_period(text_a), _bank_period(text_b)
    dates_a, dates_b = _bank_transaction_dates(text_a), _bank_transaction_dates(text_b)
    return bool(
        bank_a and bank_a == bank_b
        and period_a and period_a == period_b
        and dates_a and dates_b and dates_b[0] > dates_a[-1]
    )


def _agreement_footer(text):
    for line in reversed([line.strip() for line in text.splitlines() if line.strip()]):
        normalized = normalize_text(line)
        normalized = re.sub(r"\bpage\s+\d+\s+(?:of|/)\s+\d+\b", "", normalized).strip()
        if "agreement" in normalized and len(normalized.split()) >= 3:
            return normalized
    return None


def _vendor_agreement_continues(text_a, text_b):
    clauses_a = [int(value) for value in _CLAUSE_NUMBER_RE.findall(text_a)]
    clauses_b = [int(value) for value in _CLAUSE_NUMBER_RE.findall(text_b)]
    footer_a, footer_b = _agreement_footer(text_a), _agreement_footer(text_b)
    return bool(
        clauses_a and clauses_b
        and clauses_b[0] == clauses_a[-1] + 1
        and footer_a and footer_a == footer_b
    )


def _previous_document_complete(label, text):
    if label == "invoice":
        return _invoice_complete(text)
    completion_patterns = {
        "bank_statement": r"\b(?:end\s+of\s+statement|closing\s+balance)\b",
        "purchase_order": r"\b(?:total\s+po\s+value|net\s+order\s+value|total\s+order\s+value)\b",
        "vendor_agreement": r"\bin\s+witness\s+whereof\b",
    }
    pattern = completion_patterns.get(label)
    return bool(pattern and re.search(pattern, text, re.IGNORECASE))


def inherit_continuation_types(results, invoice_settings=None):
    """Inherit the first page's type while the current group has no boundary conflict."""
    if not results:
        return results
    group = [results[0]]
    for current in results[1:]:
        if _continues(group[-1], current, invoice_settings, group=group):
            original_label = current.get("label")
            label = group[0].get("label")
            if original_label != label:
                current["continuation_inherited"] = True
            current["continuation_review"] = (
                original_label == "UNKNOWN" or _readable_character_count(current) < 10
            )
            current["label"] = label
            group.append(current)
        else:
            if _unknown_title_conflict(group, current):
                current["label"] = "others"
                current["reason"] = "unrecognized title with conflicting document identity"
            group = [current]
    return results


def _readable_character_count(page):
    text = page.get("ocr_chars")
    if isinstance(text, int):
        return text
    return len(re.sub(r"[^A-Za-z0-9]", "", _text(page)))


def _continues(previous, current, invoice_settings=None, group=None):
    pages = list(group or [previous])
    anchor = pages[0]
    label = anchor.get("label")
    if label in ("BLANK_PAGE", "UNKNOWN", "ERROR"):
        return False
    if current.get("label") in ("BLANK_PAGE", "ERROR") or current.get("mixed_document_conflict"):
        return False

    page_texts = [_text(page) for page in pages] + [_text(current)]
    if any(not text.strip() for text in page_texts):
        return False
    if any(
        page.get("label") in ("BLANK_PAGE", "ERROR") or page.get("status") == "ERROR"
        for page in pages + [current]
    ):
        return False
    title = document_title(page_texts[-1])
    unknown_title_conflict = _unknown_title_conflict(pages, current)
    if title is not None and title != label and not (
        title == "others"
        and current.get("label") != "others"
        and not unknown_title_conflict
    ):
        return False
    if unknown_title_conflict:
        return False
    if title == label and _title_header_identity_conflict(
        _text(anchor), page_texts[-1], label
    ):
        return False
    if _high_confidence_new_document(label, current, page_texts[-1]):
        return False

    for index, text_a in enumerate(page_texts):
        if any(_identity_conflict(label, text_a, text_b) for text_b in page_texts[index + 1:]):
            return False
    identifiers = []
    for text in page_texts:
        for identifier in _distinct_identifiers(label, text):
            if any(
                fuzzy_equal(identifier, existing) if label == "invoice" else identifier == existing
                for existing in identifiers
            ):
                continue
            identifiers.append(identifier)
    return len(identifiers) <= 1


def segment_pages(results, invoice_settings=None):
    """Return 0-based contiguous page groups, splitting on uncertain boundaries."""
    if not results:
        return []
    groups = [[0]]
    for index in range(1, len(results)):
        current_group = [results[group_index] for group_index in groups[-1]]
        if _continues(results[index - 1], results[index], invoice_settings, group=current_group):
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups
