"""Find MultiCaRe images that fit a PatienOS case and attach them to its test results.

MultiCaRe (https://github.com/mauro-nievoff/MultiCaRe_Dataset, Zenodo record
20416562) has ~98,000 de-identified cases from PubMed Central case reports and
~139,000 images with captions, labels and per-article licences.

Two steps, with a person choosing in between (an image comes from a different
real patient, so its caption has to fit this case's story):

  1. search: patients of the same sex and a similar age whose case text matches
     the diagnosis, with images of the right kind (e.g. chest X-ray). Prints the
     best candidates and saves them.

       uv run --with pandas --with pyarrow --with remotezip python scripts/multicare_match.py \\
           search margaret_heart_failure_hoh cxr --terms "heart failure" "pulmonary oedema" "pulmonary edema"

  2. attach: copies one chosen image into data/media/<case>/ and adds it, with its
     caption, citation and licence, to the case's result for that test.

       uv run --with pandas --with pyarrow --with remotezip python scripts/multicare_match.py \\
           attach margaret_heart_failure_hoh cxr PMC1234567_figure1_undivided_1_1.jpg

  `values` lists the image labels in the data (to tune --image-type/--subtype/--region).

Data: the three tables (~240 MB) download once into var/multicare/. Images are
read one by one out of the 0.1-0.9 GB zip archives with HTTP range requests, so
the archives themselves are never downloaded.

Licences: the dataset as a whole is CC BY-NC-SA 4.0; each article has its own
licence. By default only CC BY (and CC0) articles are offered, which allow any
use with attribution. --allow-nc also offers non-commercial ones (CC BY-NC,
-NC-SA, -NC-ND): fine for teaching, not for a commercial product. Every attached
image records its citation and licence in the case file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = ROOT / "data" / "cases"
MEDIA_DIR = ROOT / "data" / "media"
DATA_DIR = ROOT / "var" / "multicare"
ZENODO = "https://zenodo.org/records/20416562/files"
TABLES = ["cases.parquet", "captions_and_labels.csv", "metadata.parquet"]
OPEN_LICENCES = {"CC BY", "CC0"}
NC_LICENCES = {"CC BY-NC", "CC BY-NC-SA", "CC BY-NC-ND"}

# Which images fit each orderable test (patienos data/investigations.json ids).
# Label values come from the dataset (see `values`); None = any.
IMAGE_KINDS: dict[str, dict[str, str | None]] = {
    "cxr": {"image_type": "radiology", "image_subtype": "x_ray", "radiology_region": "thorax"},
    "axr": {"image_type": "radiology", "image_subtype": "x_ray", "radiology_region": "abdomen"},
    "ct_chest": {"image_type": "radiology", "image_subtype": "ct", "radiology_region": "thorax"},
    "ct_abdomen": {"image_type": "radiology", "image_subtype": "ct", "radiology_region": "abdomen"},
    "ct_head": {"image_type": "radiology", "image_subtype": "ct", "radiology_region": "head"},
    "mri_brain": {"image_type": "radiology", "image_subtype": "mri", "radiology_region": "head"},
    "mrcp": {"image_type": "radiology", "image_subtype": "mri", "radiology_region": "abdomen"},
    "us_abdomen": {"image_type": "radiology", "image_subtype": "ultrasound", "radiology_region": "abdomen"},
    "echo": {"image_type": "radiology", "image_subtype": "ultrasound", "radiology_region": "thorax"},
    "ecg": {"image_type": "electrography", "image_subtype": "ekg", "radiology_region": None},
    "ogd": {"image_type": "endoscopy", "image_subtype": "gi_endoscopy", "radiology_region": None},
    "colonoscopy": {"image_type": "endoscopy", "image_subtype": "gi_endoscopy", "radiology_region": None},
}


def _download(name: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / name
    if path.is_file():
        return path
    url = f"{ZENODO}/{name}?download=1"
    print(f"Downloading {name} (once) ...", file=sys.stderr)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:  # noqa: S310 - fixed https URL
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(path)
    return path


def _tables():
    import pandas as pd

    # One row per article; `cases` holds a list of {case_id, case_text, age, gender}.
    articles = pd.read_parquet(_download("cases.parquet"), columns=["article_id", "cases"])
    articles = articles.explode("cases").dropna(subset=["cases"])
    cases = pd.concat(
        [articles[["article_id"]].reset_index(drop=True),
         pd.json_normalize(articles["cases"].tolist())[["case_id", "case_text", "age", "gender"]]],
        axis=1,
    )
    images = pd.read_csv(_download("captions_and_labels.csv"), low_memory=False)
    # One row per article; the fields sit in an `article_metadata` struct.
    raw = pd.read_parquet(_download("metadata.parquet"), columns=["article_id", "article_metadata"])
    meta = pd.concat(
        [raw[["article_id"]].reset_index(drop=True),
         pd.json_normalize(raw["article_metadata"].tolist())[["title", "journal", "year", "link", "license"]]],
        axis=1,
    )
    return cases, images, meta


def _case_json(case_id: str) -> tuple[Path, dict]:
    path = CASES_DIR / f"{case_id}.json"
    if not path.is_file():
        sys.exit(f"unknown case {case_id!r}; cases: {sorted(p.stem for p in CASES_DIR.glob('*.json'))}")
    return path, json.loads(path.read_text("utf-8"))


def _candidates_path(case_id: str, test_id: str) -> Path:
    return DATA_DIR / f"candidates_{case_id}_{test_id}.json"


def search(args) -> None:
    _, case = _case_json(args.case)
    patient = case["patient"]
    kind = dict(IMAGE_KINDS.get(args.test, {}))
    for col, value in (("image_type", args.image_type), ("image_subtype", args.subtype), ("radiology_region", args.region)):
        if value is not None:
            kind[col] = value or None
    if not kind:
        sys.exit(f"no image kind known for {args.test!r}; give --image-type/--subtype/--region")
    terms = [t.lower() for t in args.terms]
    licences = OPEN_LICENCES | (NC_LICENCES if args.allow_nc else set())

    cases, images, meta = _tables()
    sex = {"female": "Female", "male": "Male"}.get(patient["sex"])
    pool = cases[(cases.age - patient["age"]).abs() <= args.age_range]
    if sex:
        pool = pool[pool.gender == sex]
    text = pool.case_text.str.lower()
    pool = pool.assign(hits=sum(text.str.count(re.escape(t)) for t in terms))
    pool = pool[pool.hits > 0]

    imgs = images[images.license.isin(licences)]
    for col, value in kind.items():
        if value:
            imgs = imgs[imgs[col] == value]
    found = imgs.merge(pool, left_on="patient_id", right_on="case_id").merge(
        meta.drop(columns="license"), on="article_id", how="left"
    )
    found = found.sort_values(["hits", "file_size"], ascending=False).head(args.top)
    if found.empty:
        sys.exit("No matching images. Widen --age-range, add --terms, try --allow-nc, or check `values`.")

    out = []
    for i, r in enumerate(found.itertuples(), 1):
        out.append({
            "file": r.file, "caption": r.caption, "licence": r.license, "age": int(r.age),
            "gender": r.gender, "keyword_hits": int(r.hits), "article_id": r.article_id,
            "title": r.title, "journal": r.journal, "year": None if r.year != r.year else int(r.year),
            "link": r.link,
        })
        print(f"\n[{i}] {r.file}\n    {r.gender}, {int(r.age)} · {r.license} · {int(r.hits)} keyword hits")
        print(f"    {r.title} ({r.journal}, {r.year})")
        print(f"    caption: {str(r.caption)[:300]}")
    path = _candidates_path(args.case, args.test)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), "utf-8")
    print(f"\nSaved {len(out)} candidates to {path.relative_to(ROOT)}. Attach one with:\n"
          f"  ... attach {args.case} {args.test} <file>")


def _lookup(file: str) -> dict:
    """Caption, patient and citation of any image in the dataset (not only saved candidates)."""
    cases, images, meta = _tables()
    row = images[images.file == file]
    if row.empty:
        sys.exit(f"{file!r} is not an image in MultiCaRe")
    r = row.iloc[0]
    licences = OPEN_LICENCES | NC_LICENCES
    if r.license not in licences:
        sys.exit(f"{file!r} has licence {r.license!r}; only {sorted(licences)} can be attached")
    p = cases[cases.case_id == r.patient_id].iloc[0]
    m = meta[meta.article_id == p.article_id].iloc[0]
    return {
        "file": file, "caption": r.caption, "licence": r.license, "age": int(p.age),
        "gender": p.gender, "article_id": p.article_id, "title": m.title, "journal": m.journal,
        "year": m.year, "link": m.link,
    }


def attach(args) -> None:
    from remotezip import RemoteZip

    candidates = _candidates_path(args.case, args.test)
    saved = json.loads(candidates.read_text("utf-8")) if candidates.is_file() else []
    pick = next((c for c in saved if c["file"] == args.file), None) or _lookup(args.file)

    name = pick["file"]  # zip layout: PMC1/PMC10/PMC10000323_..._1_1.jpg (data_dictionary.csv)
    member = f"{name[:4]}/{name[:5]}/{name}"
    dest_dir = MEDIA_DIR / args.case
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{args.test}-{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}"
    with RemoteZip(f"{ZENODO}/{name[:4]}.zip?download=1") as z:
        dest.write_bytes(z.read(member))

    citation = f"{pick['title']}. {pick['journal']} {pick['year'] or ''}. {pick['article_id']}, {pick['licence']}. {pick['link']} (via MultiCaRe)"
    path, case = _case_json(args.case)
    investigations = case["instructor_only"].setdefault("investigations", [])
    entry = next((i for i in investigations if i["id"] == args.test), None)
    if entry is None:  # the image alone; the result text falls back to the catalogue's
        entry = {"id": args.test}
        investigations.append(entry)
    entry.setdefault("images", []).append({
        "file": f"{args.case}/{dest.name}",
        "caption": pick["caption"],
        "source": re.sub(r"\s+", " ", citation).strip(),
    })
    path.write_text(json.dumps(case, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"Saved {dest.relative_to(ROOT)} and added it to {args.test} in {path.relative_to(ROOT)}.")
    if not entry.get("result"):
        print("Note: this test has no result text in the case; write one that matches the image.")


def values(args) -> None:
    import pandas as pd

    images = pd.read_csv(_download("captions_and_labels.csv"))
    for col in ("license", "image_type", "image_subtype", "radiology_region"):
        print(f"\n{col}:\n{images[col].value_counts().head(40).to_string()}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="find candidate images for a case's test")
    s.add_argument("case")
    s.add_argument("test", help="a test id from data/investigations.json, e.g. cxr")
    s.add_argument("--terms", nargs="+", required=True, help="words the case text should contain")
    s.add_argument("--age-range", type=int, default=10, help="years either side of the patient's age")
    s.add_argument("--image-type")
    s.add_argument("--subtype", help="image_subtype; '' for any")
    s.add_argument("--region", help="radiology_region; '' for any")
    s.add_argument("--allow-nc", action="store_true", help="also offer non-commercial licences")
    s.add_argument("--top", type=int, default=8)
    s.set_defaults(func=search)
    a = sub.add_parser("attach", help="copy a chosen image into the case")
    a.add_argument("case")
    a.add_argument("test")
    a.add_argument("file", help="the image file name from `search`")
    a.set_defaults(func=attach)
    v = sub.add_parser("values", help="list the dataset's image labels and licences")
    v.set_defaults(func=values)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
