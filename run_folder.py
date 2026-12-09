"""Sample batch test: classify every file in INPUT_DIR with the same pipeline as the web app.
Keep this file in the project root (next to the 'app' folder) and run:  venv\\Scripts\\python run_folder.py
Optional:  venv\\Scripts\\python run_folder.py "D:\\input" "D:\\output"
"""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

from app import convert, jobs, logging_setup

HERE = Path(__file__).resolve().parent
INPUT_DIR = Path(r"D:\Doc_classifier_app\Testing documents\Gemini")
OUTPUT_DIR = Path(r"D:\Doc_classifier_app\Testing documents\Gemini")

def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else INPUT_DIR
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT_DIR
    if not src.is_dir():
        sys.exit(f"Input folder not found: {src}")
    files = sorted(f for f in src.iterdir() if f.is_file() and convert.kind_of(f.name))
    if not files:
        sys.exit(f"No supported documents in: {src}")
    out.mkdir(parents=True, exist_ok=True)
    logging_setup.setup()
    manager = jobs.manager()
    rows = []

    for n, f in enumerate(files, 1):
        print(f"[{n}/{len(files)}] {f.name}", flush=True)
        row = {"file": f.name, "status": "", "pages": "", "documents": "", "grouping": "", "error": ""}
        try:
            kind = convert.kind_of(f.name)
            if not convert.signature_ok(f, f.suffix):
                raise ValueError("not a valid file of this type")
            if convert.needs_password(f, kind):
                row["status"] = "skipped (password protected)"
            else:
                # The app deletes its upload after processing, so give it a COPY.
                copy = jobs.UPLOADS / f"{int(time.time() * 1000)}_{f.name}"
                shutil.copy2(f, copy)
                job = manager.submit(f.name, copy, str(out.resolve()), kind, False)
                manager.q.join()          # wait until this file is finished
                row["status"] = job["status"]
                row["error"] = job["error"] or ""
                if job["status"] == "done":
                    report = json.loads(Path(job["json_report"]).read_text(encoding="utf-8"))
                    row["pages"] = report["total_pages"]
                    row["documents"] = report["total_documents"]
                    row["grouping"] = "; ".join(
                        f"{d['document_type']} [{d['page_range']}]" for d in report["documents"])
        except Exception as e:             # one bad file must not stop the loop
            row.update(status="error", error=str(e))
        print(f"    {row['status']}  documents={row['documents']}  {row['grouping']} {row['error']}")
        rows.append(row)

    summary = out / "summary.csv"
    with open(summary, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nFinished {len(rows)} file(s). Summary: {summary}")


if __name__ == "__main__":
    main()
