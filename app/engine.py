"""Page classification engine: PP-OCRv6 + weighted keywords (+ optional Nutrient v1 image model) -> final label."""
import json
import logging
import re
import threading
import time

import cv2
import numpy as np
from PIL import Image

try:
    import pymupdf
except ImportError:                      # older PyMuPDF
    import fitz as pymupdf

from .categories import DOCUMENT_TITLES, LABELS, REFERENCE_KEYWORDS

log = logging.getLogger("docapp.engine")


# ------------------------------------------------------------------ text helpers
def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"['\u2019`]", "", text)                 # father's -> fathers
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_ignored(norm_text, patterns):
    for p in patterns:
        norm_text = re.sub(p, " ", norm_text)
    return re.sub(r"\s+", " ", norm_text).strip()


_TITLE_FIELD_SUFFIXES = {
    "date", "number", "no", "amount", "id", "reference", "expiry", "validity",
}
_TITLE_TABLE_TERMS = {
    "amount", "balance", "credit", "date", "debit", "description", "item",
    "items", "particulars", "qty", "quantity", "rate", "tax", "total",
    "transaction", "unit",
}
_TITLE_TRAILING_TAGS = {
    "advice", "card", "certificate", "copy", "document", "original", "residence", "specimen",
}
_GENERIC_DOCUMENT_TITLE_TERMS = {
    "bill", "certificate", "checklist", "form", "letter", "log", "memo", "minutes",
    "notice", "record", "report", "schedule", "statement", "summary", "circular",
}


def _title_line_match(line, normalized, phrase, match):
    prefix = normalized[:match.start()].strip()
    if re.search(
        r"\b(?:not\s+(?:a|for)(?:\s+tax)?|instead\s+of(?:\s+a)?|against)\s*$",
        prefix,
    ):
        return False
    following = normalized[match.end():].strip().split()
    if match.start() == 0:
        if len(phrase.split()) == 1 and (":" in line or re.search(r"\d", line)):
            return False
        return not following or following[0] not in _TITLE_FIELD_SUFFIXES
    if ":" in line or re.search(r"\d", line):
        return False
    words = re.findall(r"[A-Za-z]+", line)
    phrase_words = set(normalize_text(phrase).split())
    if (
        not words
        or len(words) > 12
        or not all(
            word.isupper() or word[0].isupper()
            or word.lower() in phrase_words
            or word.lower() in {"a", "and", "by", "for", "from", "in", "of", "on", "the", "to", "with"}
            for word in words
        )
        or _TITLE_TABLE_TERMS.intersection(
            word.lower() for word in words if word.lower() not in phrase_words
        )
    ):
        return False
    if following and following[0] in _TITLE_FIELD_SUFFIXES:
        return False
    return True


def _generic_document_title(lines):
    for line in lines:
        raw = line.strip()
        words = re.findall(r"[A-Za-z]+", raw)
        if (
            2 <= len(words) <= 8
            and not re.search(r"[:\d]", raw)
            and any(word.lower() in _GENERIC_DOCUMENT_TITLE_TERMS for word in words)
            and all(word.isupper() or word[0].isupper() for word in words)
            and not _TITLE_TABLE_TERMS.intersection(word.lower() for word in words)
        ):
            return "others"
    return None


def _shared_column_document_title(lines):
    right_column_segments = [
        re.split(r"[ \t]{2,}", line.strip())[-1]
        for line in lines
    ]
    matches = []
    for start in range(len(right_column_segments)):
        for end in range(start + 2, min(start + 4, len(right_column_segments) + 1)):
            combined = normalize_text(" ".join(right_column_segments[start:end]))
            for label, phrases in DOCUMENT_TITLES.items():
                for phrase in phrases:
                    phrase = normalize_text(phrase)
                    if len(phrase.split()) < 2:
                        continue
                    pattern = r"(?<![a-z0-9])" + r"\s+".join(
                        map(re.escape, phrase.split())
                    ) + r"(?![a-z0-9])"
                    match = re.match(pattern + r"(?:\s|$)", combined)
                    following = combined[match.end():].split() if match else []
                    if match and (
                        not following or following[0] not in _TITLE_FIELD_SUFFIXES
                    ):
                        matches.append((start, -len(phrase), label))
    return min(matches)[2] if matches else None


def document_title(raw_text):
    """Find the earliest supported document title in the first six OCR lines."""
    lines = str(raw_text).splitlines()[:6]
    for line in lines:
        segments = re.split(r"[ \t]{2,}", line.strip())
        for segment in segments:
            normalized = normalize_text(segment)
            compact_normalized = normalized.replace(" ", "")
            candidates = []
            for label, phrases in DOCUMENT_TITLES.items():
                is_reference_line = any(
                    re.search(
                        r"(?<![a-z0-9])" + r"\s+".join(map(re.escape, normalize_text(reference).split())) + r"(?![a-z0-9])",
                        normalized,
                    )
                    for reference in REFERENCE_KEYWORDS.get(label, {})
                )
                for phrase in phrases:
                    phrase = normalize_text(phrase)
                    if (
                        len(phrase.split()) == 1
                        and len(normalized.split()) == 1
                        and len(segments) > 1
                    ):
                        continue
                    phrase_pattern = r"(?<![a-z0-9])" + r"\s+".join(map(re.escape, phrase.split())) + r"(?![a-z0-9])"
                    match = re.search(phrase_pattern, normalized)
                    if (
                        match
                        and match.start() == 0
                        and _title_line_match(segment, normalized, phrase, match)
                    ):
                        candidates.append((match.start(), -len(phrase), label))
                    elif (
                        not is_reference_line
                        and match
                        and _title_line_match(segment, normalized, phrase, match)
                    ):
                        candidates.append((match.start(), -len(phrase), label))
                    elif (
                        not match
                        and not is_reference_line
                        and len(phrase.replace(" ", "")) >= 5
                        and compact_normalized.endswith(phrase.replace(" ", ""))
                    ):
                        candidates.append((len(normalized) - len(phrase), -len(phrase), label))
            po_title = re.search(r"(?<![A-Z0-9])PO\s*#", segment, re.IGNORECASE)
            if po_title:
                candidates.append((po_title.start(), -4, "purchase_order"))
            if candidates:
                return min(candidates)[2]

    # Some extractors place a multi-word heading on separate lines, sometimes
    # with address or registration text between its words.
    candidates = []
    for label, phrases in DOCUMENT_TITLES.items():
        for phrase in phrases:
            phrase = normalize_text(phrase)
            if len(phrase.split()) < 2:
                continue
            words = phrase.split()
            line_indexes = []
            previous_index = -1
            for word in words:
                word_pattern = r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])"
                next_index = next(
                    (
                        index for index in range(previous_index + 1, len(lines))
                        if re.search(word_pattern, normalize_text(lines[index]))
                        and normalize_text(lines[index]).endswith(word)
                    ),
                    None,
                )
                if next_index is None or (
                    previous_index >= 0 and next_index - previous_index > 3
                ):
                    line_indexes = []
                    break
                line_indexes.append(next_index)
                previous_index = next_index
            if not line_indexes:
                continue
            if any(
                re.search(
                    r"(?<![a-z0-9])" + r"\s+".join(map(re.escape, words)) + r"(?![a-z0-9])",
                    normalize_text(line),
                )
                for line in lines
            ):
                continue
            candidates.append((line_indexes[0], -len(phrase), label))
    if candidates:
        return min(candidates)[2]
    shared_column_title = _shared_column_document_title(lines)
    if shared_column_title:
        return shared_column_title
    return _generic_document_title(lines)


def kw_match(norm_text, compact_text, phrase):
    """Whole-word match (so 'pay' does not match 'payment'); spaces-removed fallback for long phrases (OCR drops spaces)."""
    p = normalize_text(phrase)
    if not p:
        return False
    if re.search(r"(?<![a-z0-9])" + r"\s+".join(map(re.escape, p.split())) + r"(?![a-z0-9])", norm_text):
        return True
    c = p.replace(" ", "")
    return " " in p and len(c) >= 8 and c in compact_text


def _receipt_bonus_applies(norm_text, compact_text, title):
    receipt_phrases = ("thank you", "visit again", "paid by")
    invoice_markers = ("gstin", "invoice no", "invoice number", "bill to")
    return (
        title != "invoice"
        and all(kw_match(norm_text, compact_text, phrase) for phrase in receipt_phrases)
        and not any(kw_match(norm_text, compact_text, marker) for marker in invoice_markers)
    )


def _classification_text(raw_text):
    lines = []
    for line in str(raw_text).splitlines():
        line = re.sub(r"\bsynthetic\s+sample\b", " ", line, flags=re.IGNORECASE)
        if re.fullmatch(r"\s*(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?\s*", line, re.IGNORECASE):
            continue
        if re.fullmatch(r"\s*(?:x{2,}\s*)+\s*", line, re.IGNORECASE):
            continue
        lines.append(line)
    return "\n".join(lines)


def text_evidence(raw_text, cfg):
    norm = strip_ignored(normalize_text(_classification_text(raw_text)), cfg["ignore_phrases"])
    compact = norm.replace(" ", "")
    title = document_title(raw_text)
    receipt_bonus = _receipt_bonus_applies(norm, compact, title)
    scores, matched = {}, {}
    for label in LABELS:
        entry = cfg["keywords"][label]
        keywords = dict(entry["keywords"])
        if label in ("purchase_order", "eway_bill") and title != label:
            keywords = {}
        if label == "invoice" and title != label:
            keywords.pop("invoice", None)
            keywords.pop("tax invoice", None)
        if label == "delivery_challan" and title != label:
            keywords.pop("delivery challan", None)
            keywords.pop("delivery note", None)
        if title == label:
            keywords.update(REFERENCE_KEYWORDS.get(label, {}))
        m = {w: wt for w, wt in keywords.items() if kw_match(norm, compact, w)}
        if label == title:
            m["document title"] = 4
        matched[label] = m
        keyword_score = sum(weight for word, weight in m.items() if word != "document title")
        score = keyword_score / entry["scale"] + (0.4 if label == title else 0.0)
        if label == "receipt" and receipt_bonus:
            score += 0.3
        scores[label] = min(score, 1.0)
    return scores, matched


# ------------------------------------------------------------------ image helpers
def ink_ratio(image):
    """Share of clearly-dark pixels vs the LOCAL background (robust to shadows/tints), ignoring a 6% border."""
    g = np.asarray(image.convert("L").resize((300, max(1, int(300 * image.height / image.width)))), dtype=np.uint8)
    h, w = g.shape; g = g[int(h * .06):max(int(h * .94), int(h * .06) + 1), int(w * .06):max(int(w * .94), int(w * .06) + 1)]
    g = cv2.medianBlur(g, 3)
    bg = cv2.medianBlur(g, 31)
    return float(((bg.astype(np.int16) - g.astype(np.int16)) > 40).mean())


def normalise_illumination(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = cv2.GaussianBlur(cv2.dilate(g, np.ones((25, 25), np.uint8)), (0, 0), 15)
    n = np.clip(g.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(n, cv2.COLOR_GRAY2RGB)


def render_page(page, zoom):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


# ------------------------------------------------------------------ PP-OCRv6 hybrid OCR (loaded once)
PADDLE_OCRV6_DET = "PP-OCRv6_medium_det"
PADDLE_OCRV6_REC = "PP-OCRv6_medium_rec"
_detector = None
_recognizer = None
_ocr_lock = threading.Lock()


def ocr_engine():
    global _detector, _recognizer
    with _ocr_lock:
        if _detector is None or _recognizer is None:
            from paddleocr import TextDetection, TextRecognition
            _detector = TextDetection(model_name=PADDLE_OCRV6_DET, engine="onnxruntime")
            _recognizer = TextRecognition(model_name=PADDLE_OCRV6_REC, engine="onnxruntime")
            log.info("PP-OCRv6 loaded: detector=%s, recognizer=%s", PADDLE_OCRV6_DET, PADDLE_OCRV6_REC)
    return _detector, _recognizer


def get_detection_polygons(result):
    if hasattr(result, "json"):
        result = result.json
    if callable(result):
        result = result()
    if isinstance(result, dict):
        result = result.get("res", result)
        return result.get("dt_polys", [])
    return []


def sort_boxes(boxes):
    boxes = list(boxes)
    boxes.sort(key=lambda box: (
        int(np.min(np.asarray(box)[:, 1]) // 15),
        int(np.min(np.asarray(box)[:, 0]))
    ))
    return boxes


def crop_text_region(image, polygon):
    polygon = np.asarray(polygon, dtype=np.float32)
    if polygon.ndim != 2 or polygon.shape[1] < 2 or polygon.size == 0:
        return np.empty((0, 0, 3), dtype=image.dtype)
    x_min = max(0, int(np.min(polygon[:, 0])))
    y_min = max(0, int(np.min(polygon[:, 1])))
    x_max = min(image.shape[1], int(np.max(polygon[:, 0])) + 1)
    y_max = min(image.shape[0], int(np.max(polygon[:, 1])) + 1)
    return image[y_min:y_max, x_min:x_max]


def recognize_crop(recognizer, crop):
    if crop is None or crop.size == 0:
        return ""
    result = recognizer.predict(input=crop)
    if not result:
        return ""
    item = result[0]
    if hasattr(item, "json"):
        item = item.json
    if callable(item):
        item = item()
    if isinstance(item, dict):
        item = item.get("res", item)
        return str(item.get("rec_text", "")).strip()
    return ""


def run_ocr(rgb):
    detector, recognizer = ocr_engine()
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    text_lines = []
    detection_result = detector.predict(input=image)
    for result in detection_result:
        boxes = sort_boxes(get_detection_polygons(result))
        for polygon in boxes:
            crop = crop_text_region(image, polygon)
            text = recognize_crop(recognizer, crop)
            if text:
                text_lines.append({"text": text, "confidence": None})
    return "\n".join(line["text"] for line in text_lines), text_lines


PAGE_DETECTION_THRESHOLDS = {
    "min_text_chars": 40,
    "min_text_words": 5,
    "scanned_image_coverage": 0.70,
}


def _image_coverage(page, image_blocks):
    rects = []
    for block in image_blocks:
        x0, y0, x1, y1 = block.get("bbox", (0, 0, 0, 0))
        x0, y0 = max(x0, page.rect.x0), max(y0, page.rect.y0)
        x1, y1 = min(x1, page.rect.x1), min(y1, page.rect.y1)
        if x1 > x0 and y1 > y0:
            rects.append((x0, y0, x1, y1))
    if not rects:
        return 0.0

    x_edges = sorted({edge for rect in rects for edge in (rect[0], rect[2])})
    covered_area = 0.0
    for left, right in zip(x_edges, x_edges[1:]):
        if right <= left:
            continue
        x_mid = (left + right) / 2
        intervals = sorted(
            (rect[1], rect[3]) for rect in rects if rect[0] <= x_mid < rect[2]
        )
        covered_height = 0.0
        if intervals:
            start, end = intervals[0]
            for next_start, next_end in intervals[1:]:
                if next_start > end:
                    covered_height += end - start
                    start, end = next_start, next_end
                else:
                    end = max(end, next_end)
            covered_height += end - start
        covered_area += (right - left) * covered_height

    page_area = page.rect.width * page.rect.height
    return min(covered_area / page_area, 1.0) if page_area else 0.0


def detect_page_type(
    page,
    min_text_chars=PAGE_DETECTION_THRESHOLDS["min_text_chars"],
    min_text_words=PAGE_DETECTION_THRESHOLDS["min_text_words"],
    scanned_image_coverage=PAGE_DETECTION_THRESHOLDS["scanned_image_coverage"],
):
    """Classify a PDF page from its text layer and raster-image coverage."""
    blocks = page.get_text("dict", sort=True).get("blocks", [])
    text = "\n".join(
        span.get("text", "")
        for block in blocks if block.get("type") == 0
        for line in block.get("lines", [])
        for span in line.get("spans", [])
    )
    text_chars = len(re.findall(r"[a-z0-9]", text.lower()))
    text_words = len(re.findall(r"[a-z0-9]+", text.lower()))
    image_blocks = [block for block in blocks if block.get("type") == 1]
    image_coverage = _image_coverage(page, image_blocks)

    if image_coverage >= scanned_image_coverage:
        page_type = "scanned"
    elif text_chars >= min_text_chars and text_words >= min_text_words:
        page_type = "digital"
    else:
        page_type = "ambiguous"
    return {
        "page_type": page_type,
        "embedded_text_chars": text_chars,
        "embedded_text_words": text_words,
        "image_coverage": round(image_coverage, 4),
    }


def _text_lines(text):
    return [{"text": line.strip(), "confidence": None} for line in text.splitlines() if line.strip()]


def extract_page_text(page, cfg, image=None):
    """Extract one page directly when digital; otherwise use PP-OCRv6 as the fallback."""
    detection = detect_page_type(page)
    direct_text = page.get_text("text", sort=True).strip()
    direct_chars = len(re.findall(r"[a-z0-9]", direct_text.lower()))
    if detection["page_type"] == "digital":
        return dict(
            detection, text=direct_text, lines=_text_lines(direct_text),
            extraction_method="pymupdf", ocr_attempted=False, ocr_time=0.0,
        )

    if image is None:
        image = render_page(page, cfg["ocr"]["render_zoom"])
    started = time.perf_counter()
    ocr_text, ocr_lines = run_ocr(np.asarray(image.convert("RGB")))
    ocr_time = time.perf_counter() - started
    ocr_chars = len(re.findall(r"[a-z0-9]", ocr_text.lower()))
    min_chars = cfg["blank"]["min_chars"]
    if direct_text and (ocr_chars < min_chars or direct_chars > ocr_chars):
        return dict(
            detection, text=direct_text, lines=_text_lines(direct_text),
            extraction_method="ppocrv6+text-layer-fallback",
            ocr_attempted=True, ocr_time=round(ocr_time, 3),
        )
    return dict(
        detection, text=ocr_text, lines=ocr_lines,
        extraction_method="ppocrv6", ocr_attempted=True, ocr_time=round(ocr_time, 3),
    )


# ------------------------------------------------------------------ Nutrient v1 image model (optional, local, Apache-2.0)
class ImageModel:
    def __init__(self):
        self.state, self.message, self.providers = "idle", "not loaded", []
        self._sig, self._lock, self._predict = None, threading.Lock(), None

    def status(self):
        return {"state": self.state, "message": self.message, "providers": self.providers}

    def ensure(self, cfg):
        """Load (or reload when image-model settings changed). Never raises: on failure the app runs OCR-only."""
        m = cfg["image_model"]
        sig = json.dumps([m["enabled"], m["repo"], m["device"], m["prompts"]], sort_keys=True)
        with self._lock:
            if sig == self._sig:
                return self.state == "ready"
            self._sig = sig
            if not m["enabled"]:
                self.state, self.message, self._predict = "disabled", "disabled in configuration (OCR keywords only)", None
                return False
            self.state, self.message = "loading", "downloading / loading Nutrient v1 (first run downloads ~2.2 GB)"
            try:
                self._predict = self._load(m)
                self.state, self.message = "ready", f"Nutrient v1 ready ({', '.join(self.providers)})"
                log.info(self.message); return True
            except Exception as e:
                self._predict, self.state = None, "error"
                self.message = f"image model unavailable, using OCR keywords only: {type(e).__name__}: {e}"
                log.error(self.message); return False

    def _load(self, m):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoImageProcessor, AutoTokenizer
        repo, sub = m["repo"], "modules/omni-image"
        paths = {n: hf_hub_download(repo_id=repo, filename=f"{sub}/{n}") for n in ("image_model.onnx", "text_model.onnx", "config.json")}
        cal = json.load(open(paths["config.json"], encoding="utf-8"))["calibration"]
        avail = ort.get_available_providers()
        want_gpu = m["device"] == "cuda" or (m["device"] == "auto" and "CUDAExecutionProvider" in avail)
        if m["device"] == "cuda" and "CUDAExecutionProvider" not in avail:
            log.warning("device=cuda requested but onnxruntime has no CUDA provider (install onnxruntime-gpu); using CPU")
            want_gpu = False
        provs = (["CUDAExecutionProvider"] if want_gpu else []) + ["CPUExecutionProvider"]
        img_s = ort.InferenceSession(paths["image_model.onnx"], providers=provs)
        txt_s = ort.InferenceSession(paths["text_model.onnx"], providers=provs)
        self.providers = img_s.get_providers()
        proc = AutoImageProcessor.from_pretrained(repo, subfolder=sub)
        tok = AutoTokenizer.from_pretrained(repo, subfolder=sub)
        names = list(m["prompts"].keys())
        t = tok([m["prompts"][n] for n in names], padding=True, truncation=True, max_length=64, return_tensors="np")
        emb = txt_s.run(["text_emb"], {"input_ids": t["input_ids"].astype(np.int64), "attention_mask": t["attention_mask"].astype(np.int64)})[0]
        scale, bias = float(cal["scale"]), float(cal["bias"])

        def predict(image):
            pv = proc(images=[image.convert("RGB")], return_tensors="np")["pixel_values"].astype(np.float16)
            ie = img_s.run(["image_emb"], {"pixel_values": pv})[0]
            p = 1.0 / (1.0 + np.exp(-(scale * (ie @ emb.T)[0] + bias)))
            return {names[i]: float(p[i]) for i in range(len(names))}
        return predict

    def predict(self, image):
        return self._predict(image) if self._predict else None


IMAGE = ImageModel()


# ------------------------------------------------------------------ fusion + decision
def combine(image_scores, ocr_scores, cfg):
    wi, wo = cfg["weights"]["image"], cfg["weights"]["ocr"]
    if image_scores is None:                       # OCR-only mode: the OCR evidence carries full weight
        wi, wo = 0.0, 1.0
    final = {l: wi * (image_scores or {}).get(l, 0.0) + wo * ocr_scores[l] for l in LABELS}
    return dict(sorted(final.items(), key=lambda x: x[1], reverse=True))


def decide(
    final,
    matched,
    cfg,
    preferred_label=None,
    text_scores=None,
    title_label=None,
    receipt_bonus=False,
):
    t = cfg["thresholds"]
    ranked = list(final.items()); best, score = ranked[0]; second, s2 = ranked[1]
    if text_scores:
        text_label = max(text_scores, key=text_scores.get)
        text_score = text_scores[text_label]
        if title_label in LABELS:
            status = (
                "HIGH EVIDENCE" if text_scores[title_label] >= t["high"]
                else "MEDIUM EVIDENCE" if text_scores[title_label] >= t["medium"]
                else "LOW EVIDENCE"
            )
            reason = (
                "document title is outside the supported types"
                if title_label == "others"
                else "document title identifies the page type"
            )
            return title_label, text_scores[title_label], status, reason
        if (
            title_label == text_label and text_score >= 0.90
        ) or (
            receipt_bonus and text_label == "receipt" and text_score >= 0.90
        ):
            reason = "strong document-title text evidence" if title_label == text_label else "strong receipt text evidence"
            return text_label, text_score, "HIGH EVIDENCE", reason
    if preferred_label is not None:
        score = final[preferred_label]
        status = "HIGH EVIDENCE" if score >= t["high"] else "MEDIUM EVIDENCE" if score >= t["medium"] else "LOW EVIDENCE"
        return preferred_label, score, status, "selected by strong image evidence"
    if not any(matched[l] for l in LABELS):
        return "UNKNOWN", score, "LOW EVIDENCE", "no keyword matched any known document type"
    if score < t["unknown"]:
        return "UNKNOWN", score, "LOW EVIDENCE", f"best evidence score {score:.2f} is below the unknown threshold {t['unknown']:.2f}"
    close = abs(score - s2) < t["review_margin"] and (cfg["review_any_pair"] or {best, second} <= {"invoice", "purchase_order"})
    if close:
        return best, score, "REVIEW REQUIRED", f"close to '{second}' ({s2:.2f})"
    status = "HIGH EVIDENCE" if score >= t["high"] else "MEDIUM EVIDENCE" if score >= t["medium"] else "LOW EVIDENCE"
    return best, score, status, ""


def classify_page(image, cfg, extraction=None):
    """OCR -> blank rule -> keyword evidence -> optional image model -> fusion -> decision."""
    t0 = time.perf_counter()
    rgb = np.array(image.convert("RGB"))
    if extraction is None:
        text, lines = run_ocr(rgb)
        extraction = {
            "page_type": "ambiguous",
            "extraction_method": "ppocrv6",
            "embedded_text_chars": 0,
            "embedded_text_words": 0,
            "image_coverage": 0.0,
            "ocr_time": time.perf_counter() - t0,
        }
    else:
        text, lines = extraction["text"], extraction["lines"]
    classification_text = _classification_text(text)
    chars = len(re.sub(r"[^A-Za-z0-9]", "", classification_text))
    ink = ink_ratio(image)
    b = cfg["blank"]
    if chars < b["min_chars"] and cfg["ocr"]["retry_on_failure"] and ink >= b["max_ink"]:
        retry_started = time.perf_counter()
        text2, lines2 = run_ocr(normalise_illumination(rgb))          # shadows/tints can make OCR return nothing
        clean_text2 = _classification_text(text2)
        chars2 = len(re.sub(r"[^A-Za-z0-9]", "", clean_text2))
        if chars2 > chars:
            text, lines, classification_text, chars = text2, lines2, clean_text2, chars2
        retry_ocr_time = time.perf_counter() - retry_started
    else:
        retry_ocr_time = 0.0
    ocr_time = extraction.get("ocr_time", 0.0)
    if extraction.get("ocr_attempted") is False:
        ocr_time = 0.0
    ocr_time += retry_ocr_time
    ocr_scores, matched = text_evidence(text, cfg)
    image_scores, image_time = None, 0.0
    m = cfg["image_model"]; skip_at = m["skip_when_ocr_evidence"]
    if m["enabled"] and not (skip_at > 0 and max(ocr_scores.values()) >= skip_at) and IMAGE.state == "ready":
        ti = time.perf_counter(); image_scores = IMAGE.predict(image); image_time = time.perf_counter() - ti
    image_top = sorted((image_scores or {}).items(), key=lambda item: item[1], reverse=True)[:5]
    has_keywords = any(
        word != "document title"
        for label_matches in matched.values()
        for word in label_matches
    )
    blank_score = (image_scores or {}).get("BLANK_PAGE", 0.0)
    base = dict(
        ocr_chars=chars, ink=round(ink, 4), ocr_text=text, ocr_lines=lines,
        ocr_time=round(ocr_time, 3), page_type=extraction["page_type"],
        extraction_method=extraction["extraction_method"],
        embedded_text_chars=extraction["embedded_text_chars"],
        embedded_text_words=extraction["embedded_text_words"],
        image_coverage=extraction["image_coverage"],
    )
    if blank_score >= 0.90 and not has_keywords:
        return dict(
            base, label="BLANK_PAGE", evidence_score=round(blank_score, 4), status="BLANK RULE",
            reason="image model identified a blank page and no document keywords matched",
            image_top=image_top, matched={}, final_scores={}, image_time=round(image_time, 3),
            image_used=True, total_time=round(time.perf_counter() - t0, 3),
        )
    best_document_image_score = max(
        (score for label, score in (image_scores or {}).items() if label in LABELS),
        default=0.0,
    )
    if (
        chars < b["min_chars"]
        and (not b["require_low_ink"] or ink < b["max_ink"])
        and best_document_image_score < 0.85
    ):
        return dict(
            base, label="BLANK_PAGE", evidence_score=1.0, status="BLANK RULE",
            reason=f"OCR found {chars} characters and the page has almost no ink",
            image_top=image_top, matched={}, final_scores={}, image_time=round(image_time, 3),
            image_used=image_scores is not None, total_time=round(time.perf_counter() - t0, 3),
        )
    final = combine(image_scores, ocr_scores, cfg)
    preferred_label = None
    text_label = max(ocr_scores, key=ocr_scores.get)
    title_label = document_title(text)
    norm = strip_ignored(normalize_text(classification_text), cfg["ignore_phrases"])
    compact = norm.replace(" ", "")
    receipt_bonus = _receipt_bonus_applies(norm, compact, title_label)
    text_override = (
        title_label in LABELS
    ) or (
        title_label == text_label and ocr_scores[text_label] >= 0.90
    ) or (
        receipt_bonus and text_label == "receipt" and ocr_scores[text_label] >= 0.90
    )
    reference_terms = REFERENCE_KEYWORDS.get(text_label, {})
    text_matches = {
        word: weight for word, weight in matched[text_label].items()
        if word != "document title" and word not in reference_terms
    }
    image_candidates = {
        label: score for label, score in (image_scores or {}).items()
        if label in LABELS or label == "BLANK_PAGE"
    }
    image_label, image_score = max(image_candidates.items(), key=lambda item: item[1], default=(None, 0.0))
    competing_text = len(text_matches) >= 2 or ocr_scores[text_label] > 0.20
    if text_override:
        final = combine(None, ocr_scores, cfg)
    elif image_label is not None and image_score >= 0.85 and not has_keywords and image_label in LABELS:
        preferred_label = image_label
    elif image_label is not None and image_score >= 0.85 and image_label != text_label:
        if document_title(text) == "delivery_challan" and image_label == "eway_bill":
            final = combine(None, ocr_scores, cfg)
        elif competing_text:
            if len(text_matches) >= 2:
                status = "REVIEW REQUIRED"
                reason = f"image predicts '{image_label}' but text evidence supports '{text_label}'"
                return dict(
                    base, label=text_label, evidence_score=round(ocr_scores[text_label], 4),
                    status=status, reason=reason, image_top=image_top,
                    matched={label: terms for label, terms in matched.items() if terms},
                    ocr_scores={label: round(score, 3) for label, score in ocr_scores.items() if score},
                    final_scores={label: round(score, 3) for label, score in list(final.items())[:5]},
                    image_time=round(image_time, 3), image_used=True,
                    total_time=round(time.perf_counter() - t0, 3),
                )
            final = combine(None, ocr_scores, cfg)
        elif image_label == "BLANK_PAGE":
            if image_score >= 0.90 and not has_keywords:
                return dict(
                    base, label="BLANK_PAGE", evidence_score=round(image_score, 4), status="BLANK RULE",
                    reason="image model identified a blank page and no document keywords matched",
                    image_top=image_top, matched={}, final_scores={}, image_time=round(image_time, 3),
                    image_used=True, total_time=round(time.perf_counter() - t0, 3),
                )
        else:
            preferred_label = image_label
    label, score, status, reason = decide(
        final, matched, cfg, preferred_label,
        text_scores=ocr_scores, title_label=title_label, receipt_bonus=receipt_bonus,
    )
    return dict(base, label=label, evidence_score=round(score, 4), status=status, reason=reason, image_top=image_top,
                matched={k: v for k, v in matched.items() if v}, ocr_scores={k: round(v, 3) for k, v in ocr_scores.items() if v},
                final_scores={k: round(v, 3) for k, v in list(final.items())[:5]}, image_time=round(image_time, 3),
                image_used=image_scores is not None, total_time=round(time.perf_counter() - t0, 3))
