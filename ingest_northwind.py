from pathlib import Path
import requests

DOCS_DIR = Path("northwind_docs")  # Make sure this matches your folder name
INGEST_URL = "http://127.0.0.1:8000/ingest"

if not DOCS_DIR.exists():
    print(f"Folder not found: {DOCS_DIR.resolve()}")
else:
    all_files = [p for p in DOCS_DIR.rglob("*") if p.is_file()]
    print(f"Found {len(all_files)} file(s): {[p.name for p in all_files]}")

    for file_path in sorted(all_files):
        if file_path.suffix.lower() in {".txt", ".md"}:
            text = file_path.read_text(encoding="utf-8")
            response = requests.post(
                INGEST_URL,
                json={
                    "text": text,
                    "document_id": file_path.stem,
                    "source": file_path.name,
                },
            )
            print(f"{file_path.name} -> {response.status_code}: {response.json()}")
        else:
            print(f"Skipped (not .txt/.md): {file_path.name}")