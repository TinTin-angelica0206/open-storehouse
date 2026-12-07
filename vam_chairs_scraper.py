from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from urllib.parse import urlparse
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
from PIL import Image, ImageOps, ImageDraw, UnidentifiedImageError
from IPython.display import display

TARGET = 300
OBJECT_QUERIES = ["chair"]
PAGE_SIZE = 50
MAX_PAGES_PER_QUERY = 100
REQUEST_DELAY = 0.2
IMAGE_SIZE = 768
API = "https://api.vam.ac.uk/v2"

# Locate the project outputs folder without depending on the notebook's current directory.
# If you move the assignment elsewhere, change DATA_DIR and CERAMICS_CSV here.
PROJECT_OUTPUTS = Path(__file__).resolve().parent
DATA_DIR = PROJECT_OUTPUTS / "VAM_Chairs_Dataset"
CERAMICS_CSV = PROJECT_OUTPUTS / "VAM_Ceramics_Dataset" / "ceramics_metadata.csv"
IMAGE_DIR = DATA_DIR / "images"
RAW_DIR = DATA_DIR / "metadata"
CSV_PATH = DATA_DIR / "chairs_metadata.csv"
for folder in (DATA_DIR, IMAGE_DIR, RAW_DIR):
    folder.mkdir(parents=True, exist_ok=True)

FIELDS = ["filename", "description", "tags", "title", "object_type", "materials",
          "techniques", "maker", "date", "place", "object_id", "accession_number",
          "description_source", "search_object_type", "source_url", "image_url",
          "image_id", "copyright", "rights_note", "downloaded_at", "sha256",
          "width", "height"]

session = requests.Session()
session.headers.update({"User-Agent": "ChairDesignCoursework/1.0 (educational collection; Python requests)"})
retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
              allowed_methods=["GET"], respect_retry_after_header=True)
session.mount("https://", HTTPAdapter(max_retries=retry))

# Do not count images or objects from the existing ceramics dataset a second time.
excluded_objects, excluded_images, excluded_hashes = set(), set(), set()
if CERAMICS_CSV.exists():
    with CERAMICS_CSV.open(newline="", encoding="utf-8-sig") as file:
        ceramics_rows = list(csv.DictReader(file))
    excluded_objects = {r["object_id"] for r in ceramics_rows}
    excluded_images = {r["image_id"] for r in ceramics_rows}
    excluded_hashes = {r["sha256"] for r in ceramics_rows}
print("Dataset folder:", DATA_DIR)
print("Target:", TARGET, "verified, unique chair images")
print("Existing ceramics records excluded:", len(excluded_objects))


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




def collect_chairs(target=TARGET):
    rows = load_existing()
    # A rerun must preserve both the topic and the separation from dataset 1.
    rows = [r for r in rows if re.search(r"\bchair(?:s)?\b", r["object_type"], re.I)
            and r["object_id"] not in excluded_objects
            and r["image_id"] not in excluded_images and r["sha256"] not in excluded_hashes]
    save_csv(rows)
    seen_objects = {r["object_id"] for r in rows}
    seen_images = {r["image_id"] for r in rows}
    seen_hashes = {r["sha256"] for r in rows}
    attempted_objects = set()
    print(f"Resuming with {len(rows)} verified chair images.", flush=True)
    if len(rows) >= target:
        return rows

    for query in OBJECT_QUERIES:
        for page in range(1, MAX_PAGES_PER_QUERY + 1):
            if len(rows) >= target:
                break
            params = {"q_object_type": query, "images_exist": 1,
                      "data_restrict": "descriptive_only", "page_size": PAGE_SIZE, "page": page}
            result = get_response(f"{API}/objects/search", params=params).json()
            records = result.get("records")
            if not isinstance(records, list):
                raise ValueError("Unexpected search schema; inspect the V&A response.")
            if page == 1:
                print("Matching catalogue records:", result.get("info", {}).get("record_count"), flush=True)
            if not records:
                break
            for summary in records:
                if len(rows) >= target:
                    break
                object_id = summary.get("systemNumber", "")
                image_id = summary.get("_primaryImageId", "")
                if (not object_id or not image_id or object_id in seen_objects
                    or object_id in attempted_objects or image_id in seen_images
                    or object_id in excluded_objects or image_id in excluded_images):
                    continue
                attempted_objects.add(object_id)
                try:
                    payload = get_detail(object_id)
                    record = payload["record"]
                    # Search within the object type, then independently check the detail record.
                    # This excludes paintings/drawings that merely mention chairs in their description.
                    if not re.search(r"\bchair(?:s)?\b", clean_text(record.get("objectType", "")), re.I):
                        continue
                    description = clean_text(record.get("summaryDescription")) or clean_text(record.get("physicalDescription"))
                    if not description:
                        log_failure(object_id, "missing_description", "No catalogue description available")
                        continue
                    base = (summary.get("_images", {}) or {}).get("_iiif_image_base_url", "")
                    if not base.startswith("https://framemark.vam.ac.uk/collections/"):
                        raise ValueError("Unexpected image-service URL")
                    image_url = base.rstrip("/") + f"/full/!{IMAGE_SIZE},{IMAGE_SIZE}/0/default.jpg"
                    filename = f"chair_{object_id}_{image_id}.jpg"
                    destination = IMAGE_DIR / filename
                    content = destination.read_bytes() if destination.exists() else get_response(image_url).content
                    width, height, digest = inspect_image(content)
                    if digest in seen_hashes or digest in excluded_hashes:
                        continue
                    row = build_row(summary, payload, query, filename, image_url, image_id, width, height, digest)
                    if not destination.exists():
                        temp = destination.with_suffix(".jpg.part")
                        temp.write_bytes(content)
                        temp.replace(destination)
                    rows.append(row)
                    save_csv(rows)
                    seen_objects.add(object_id); seen_images.add(image_id); seen_hashes.add(digest)
                    (DATA_DIR / "progress.json").write_text(json.dumps({
                        "saved": len(rows), "target": target, "query": query, "page": page,
                        "updated_at": datetime.now(timezone.utc).isoformat()
                    }, indent=2), encoding="utf-8")
                    if len(rows) % 10 == 0 or len(rows) == target:
                        print(f"Saved {len(rows)}/{target} | page {page} | {object_id} | {row['object_type']}", flush=True)
                except (requests.RequestException, OSError, ValueError, KeyError, UnidentifiedImageError) as error:
                    log_failure(object_id, "collection", error)
            if len(records) < PAGE_SIZE:
                break
    if len(rows) < target:
        raise RuntimeError(f"Only {len(rows)}/{target} valid chair images collected; check the log before claiming completion.")
    return rows

rows = collect_chairs()
print("Collection finished. CSV:", CSV_PATH)


verified_rows = load_existing()
assert len(verified_rows) >= TARGET
assert all(re.search(r"\bchair(?:s)?\b", r["object_type"], re.I) for r in verified_rows)
for key in ("filename", "object_id", "image_id", "sha256"):
    assert len({r[key] for r in verified_rows}) == len(verified_rows), f"Duplicate {key}"
assert not ({r["object_id"] for r in verified_rows} & excluded_objects)
assert not ({r["image_id"] for r in verified_rows} & excluded_images)
assert not ({r["sha256"] for r in verified_rows} & excluded_hashes)
assert all((RAW_DIR / (r["object_id"] + ".json")).exists() for r in verified_rows)
assert all(r["description"] and r["tags"] for r in verified_rows)
report = {
    "verified_images": len(verified_rows),
    "csv_rows": len(verified_rows),
    "image_files": len(list(IMAGE_DIR.glob("*.jpg"))),
    "metadata_files": len(list(RAW_DIR.glob("*.json"))),
    "with_description": sum(bool(r["description"]) for r in verified_rows),
    "with_tags": sum(bool(r["tags"]) for r in verified_rows),
    "unique_objects": len({r["object_id"] for r in verified_rows}),
    "unique_image_ids": len({r["image_id"] for r in verified_rows}),
    "unique_file_hashes": len({r["sha256"] for r in verified_rows}),
    "overlap_with_ceramics_by_object_image_or_hash": 0,
    "object_types": dict(Counter(r["object_type"] for r in verified_rows)),
    "checked_at": datetime.now(timezone.utc).isoformat(),
    "note": "Exploratory catalogue-order sample of chair designs, not a representative survey."
}
assert report["image_files"] == report["csv_rows"]
(DATA_DIR / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
print("First CSV column:", FIELDS[0])
for row in verified_rows[:3]:
    print("\n", row["filename"], "|", row["object_type"])
    print("Description:", row["description"][:220])
    print("Tags:", row["tags"])


# Inspect a sample distributed across the full collection, not only its first page.
indices = [round(i * (len(verified_rows) - 1) / 23) for i in range(24)]
sheet = Image.new("RGB", (1200, 960), "white")
draw = ImageDraw.Draw(sheet)
for cell_index, row_index in enumerate(indices):
    row = verified_rows[row_index]
    with Image.open(IMAGE_DIR / row["filename"]) as image:
        thumb = ImageOps.contain(image.convert("RGB"), (190, 210))
        x0, y0 = (cell_index % 6) * 200, (cell_index // 6) * 240
        sheet.paste(thumb, (x0 + (200-thumb.width)//2, y0 + (210-thumb.height)//2))
        draw.text((x0+8, y0+217), row["object_id"] + " | " + row["object_type"][:17], fill="black")
sheet.save(DATA_DIR / "contact_sheet.jpg", quality=92)
display(sheet)
