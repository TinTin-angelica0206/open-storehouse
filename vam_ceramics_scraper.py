from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import csv
import hashlib
import html
import io
import json
import re
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image, ImageOps, UnidentifiedImageError
from IPython.display import display

TARGET = 500
MATERIAL_QUERIES = ["porcelain", "stoneware", "earthenware"]
PER_MATERIAL = 180  # An approximate balance, not a representative sample.
PAGE_SIZE = 50
MAX_PAGES_PER_MATERIAL = 100
REQUEST_DELAY = 0.2
IMAGE_SIZE = 768
API = "https://api.vam.ac.uk/v2"
DATA_DIR = Path(__file__).resolve().parent / "VAM_Ceramics_Dataset"
IMAGE_DIR = DATA_DIR / "images"
RAW_DIR = DATA_DIR / "metadata"
CSV_PATH = DATA_DIR / "ceramics_metadata.csv"
for folder in (DATA_DIR, IMAGE_DIR, RAW_DIR):
    folder.mkdir(parents=True, exist_ok=True)

FIELDS = ["filename", "description", "tags", "title", "object_type", "materials",
          "techniques", "maker", "date", "place", "object_id", "accession_number",
          "description_source", "search_material", "source_url", "image_url",
          "image_id", "copyright", "rights_note", "downloaded_at", "sha256",
          "width", "height"]

session = requests.Session()
session.headers.update({"User-Agent": "CeramicsCoursework/1.0 (educational collection; Python requests)"})
retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
              allowed_methods=["GET"], respect_retry_after_header=True)
session.mount("https://", HTTPAdapter(max_retries=retry))
print("Dataset folder:", DATA_DIR)
print("Target:", TARGET, "verified, unique images")


def get_response(url, **kwargs):
    """Retrieve one public resource, with a small pause between requests."""
    time.sleep(REQUEST_DELAY)
    response = session.get(url, timeout=(10, 60), **kwargs)
    response.raise_for_status()
    return response


def clean_text(value):
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", value))).strip()


def field_text(value):
    """Extract labels from V&A strings, lists and named text fields."""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, list):
        return "; ".join(dict.fromkeys(filter(None, (field_text(v) for v in value))))
    if isinstance(value, dict):
        for key in ("text", "name", "place", "date", "title"):
            if key in value:
                return field_text(value[key])
    return ""


def log_failure(object_id, stage, error):
    entry = {"object_id": object_id, "stage": stage, "error": str(error),
             "time": datetime.now(timezone.utc).isoformat()}
    with (DATA_DIR / "failures.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def save_csv(rows):
    # UTF-8 with BOM also opens correctly in Excel. Filename is always first.
    temporary = CSV_PATH.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(CSV_PATH)


def inspect_image(content):
    """Fully decode the image rather than trusting an extension or HTTP 200."""
    with Image.open(io.BytesIO(content)) as image:
        image.load()
        width, height = image.size
        if min(width, height) < 80:
            raise ValueError("Image is too small")
        if image.format != "JPEG":
            raise ValueError("Expected a JPEG from the IIIF service")
    return width, height, hashlib.sha256(content).hexdigest()


def load_existing():
    rows = []
    seen_objects, seen_images, seen_hashes = set(), set(), set()
    if not CSV_PATH.exists():
        return rows
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as file:
        previous = list(csv.DictReader(file))
    for row in previous:
        try:
            filename = row["filename"]
            if Path(filename).name != filename:
                raise ValueError("Unexpected filename")
            width, height, digest = inspect_image((IMAGE_DIR / filename).read_bytes())
            if digest != row["sha256"]:
                raise ValueError("Image checksum has changed")
            if row["object_id"] in seen_objects or row["image_id"] in seen_images or digest in seen_hashes:
                raise ValueError("Duplicate record")
            seen_objects.add(row["object_id"])
            seen_images.add(row["image_id"])
            seen_hashes.add(digest)
            row["width"], row["height"] = width, height
            rows.append(row)
        except (OSError, ValueError, KeyError, UnidentifiedImageError) as error:
            log_failure(row.get("object_id", ""), "resume_validation", error)
    return rows


def get_detail(object_id):
    cache = RAW_DIR / f"{object_id}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    payload = get_response(f"{API}/museumobject/{object_id}").json()
    if not isinstance(payload.get("record"), dict):
        raise ValueError("Unexpected object-detail schema")
    temporary = cache.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(cache)
    return payload


def build_row(summary, payload, query, filename, image_url, image_id, width, height, digest):
    record = payload["record"]
    description = clean_text(record.get("summaryDescription"))
    description_source = "summaryDescription" if description else ""
    if not description:
        description = clean_text(record.get("physicalDescription"))
        description_source = "physicalDescription" if description else ""
    materials = field_text(record.get("materials", []))
    techniques = field_text(record.get("techniques", []))
    object_type = clean_text(record.get("objectType", ""))
    categories = field_text(record.get("categories", []))
    styles = field_text(record.get("styles", []))
    tag_values = [object_type] + materials.split("; ") + techniques.split("; ") + categories.split("; ") + styles.split("; ")
    tags = "; ".join(dict.fromkeys(t for t in tag_values if t))
    image_meta = payload.get("meta", {}).get("images", {}) or {}
    copyright_text = "; ".join(dict.fromkeys(
        clean_text(i.get("copyright", "")) for i in image_meta.get("_images_meta", [])
        if i.get("assetRef") == image_id and i.get("copyright")
    ))
    return dict(zip(FIELDS, [
        filename, description, tags,
        field_text(record.get("titles", [])) or clean_text(summary.get("_primaryTitle", "")),
        object_type, materials, techniques,
        field_text(record.get("artistMakerPerson", [])) or field_text(record.get("artistMakerOrganisations", [])),
        field_text(record.get("productionDates", [])), field_text(record.get("placesOfOrigin", [])),
        record["systemNumber"], record.get("accessionNumber", ""), description_source, query,
        f"https://collections.vam.ac.uk/item/{record['systemNumber']}/", image_url, image_id,
        copyright_text, "Original rights retained; check V&A terms before redistribution.",
        datetime.now(timezone.utc).isoformat(), digest, width, height
    ]))


def collect_ceramics(target=TARGET):
    rows = load_existing()
    save_csv(rows)
    seen_objects = {r["object_id"] for r in rows}
    seen_images = {r["image_id"] for r in rows}
    seen_hashes = {r["sha256"] for r in rows}
    attempts = set()
    print(f"Resuming with {len(rows)} verified images.", flush=True)
    if len(rows) >= target:
        return rows

    for query in MATERIAL_QUERIES:
        for page in range(1, MAX_PAGES_PER_MATERIAL + 1):
            query_count = sum(r["search_material"] == query for r in rows)
            if len(rows) >= target or query_count >= PER_MATERIAL:
                break
            parameters = {"q_material_technique": query, "images_exist": 1,
                          "data_restrict": "descriptive_only", "page_size": PAGE_SIZE, "page": page}
            result = get_response(f"{API}/objects/search", params=parameters).json()
            records = result.get("records")
            if not isinstance(records, list):
                raise ValueError("Unexpected search schema; inspect the API before continuing.")
            if page == 1:
                print(query, "matching catalogue records:", result.get("info", {}).get("record_count"), flush=True)
            if not records:
                break
            for summary in records:
                if len(rows) >= target or sum(r["search_material"] == query for r in rows) >= PER_MATERIAL:
                    break
                object_id = summary.get("systemNumber", "")
                image_id = summary.get("_primaryImageId", "")
                if not object_id or not image_id or object_id in seen_objects or object_id in attempts or image_id in seen_images:
                    continue
                attempts.add(object_id)
                try:
                    payload = get_detail(object_id)
                    record = payload["record"]
                    materials = field_text(record.get("materials", [])).lower()
                    # A keyword can occur in a technique; check the actual material too.
                    if query not in materials:
                        continue
                    base = (summary.get("_images", {}) or {}).get("_iiif_image_base_url", "")
                    if not base.startswith("https://framemark.vam.ac.uk/collections/"):
                        raise ValueError("Missing or unexpected image URL")
                    image_url = base.rstrip("/") + f"/full/!{IMAGE_SIZE},{IMAGE_SIZE}/0/default.jpg"
                    filename = f"ceramic_{object_id}_{image_id}.jpg"
                    destination = IMAGE_DIR / filename
                    content = destination.read_bytes() if destination.exists() else get_response(image_url).content
                    width, height, digest = inspect_image(content)
                    if digest in seen_hashes:
                        continue
                    row = build_row(summary, payload, query, filename, image_url, image_id, width, height, digest)
                    if not destination.exists():
                        temporary = destination.with_suffix(".jpg.part")
                        temporary.write_bytes(content)
                        temporary.replace(destination)
                    rows.append(row)
                    save_csv(rows)
                    seen_objects.add(object_id)
                    seen_images.add(image_id)
                    seen_hashes.add(digest)
                    if len(rows) % 10 == 0 or len(rows) == target:
                        print(f"Saved {len(rows)}/{target} | {query} | {object_id}", flush=True)
                    (DATA_DIR / "progress.json").write_text(json.dumps({
                        "saved": len(rows), "target": target, "query": query, "page": page,
                        "updated_at": datetime.now(timezone.utc).isoformat()
                    }, indent=2), encoding="utf-8")
                except (requests.RequestException, OSError, ValueError, KeyError, UnidentifiedImageError) as error:
                    log_failure(object_id, "collection", error)
            if len(records) < PAGE_SIZE:
                break
    if len(rows) < target:
        raise RuntimeError(f"Only {len(rows)}/{target} images saved. Check failures.jsonl or broaden the settings; no completion is claimed.")
    return rows

rows = collect_ceramics()
print("Collection finished. CSV:", CSV_PATH)


verified_rows = load_existing()
assert len(verified_rows) >= TARGET, f"Only {len(verified_rows)} verified files"
assert len({r["filename"] for r in verified_rows}) == len(verified_rows)
assert len({r["object_id"] for r in verified_rows}) == len(verified_rows)
assert len({r["image_id"] for r in verified_rows}) == len(verified_rows)
assert len({r["sha256"] for r in verified_rows}) == len(verified_rows)
assert all((RAW_DIR / (r["object_id"] + ".json")).exists() for r in verified_rows)
report = {
    "verified_images": len(verified_rows),
    "csv_rows": len(verified_rows),
    "with_description": sum(bool(r["description"]) for r in verified_rows),
    "with_tags": sum(bool(r["tags"]) for r in verified_rows),
    "by_search_material": dict(Counter(r["search_material"] for r in verified_rows)),
    "checked_at": datetime.now(timezone.utc).isoformat(),
    "note": "Search results are an exploratory convenience sample, not representative of all ceramics."
}
(DATA_DIR / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
print("First CSV column:", FIELDS[0])
for row in verified_rows[:3]:
    print("\n", row["filename"], "|", row["object_type"])
    print("Description:", row["description"][:250])
    print("Tags:", row["tags"])

# Contact sheet: first 12 verified images, for a quick visual check.
sheet = Image.new("RGB", (800, 660), "white")
for index, row in enumerate(verified_rows[:12]):
    with Image.open(IMAGE_DIR / row["filename"]) as image:
        thumbnail = ImageOps.contain(image.convert("RGB"), (190, 210))
        x = (index % 4) * 200 + (200 - thumbnail.width) // 2
        y = (index // 4) * 220 + (220 - thumbnail.height) // 2
        sheet.paste(thumbnail, (x, y))
sheet.save(DATA_DIR / "contact_sheet.jpg")
display(sheet)
