"""Look every reference up in Crossref, OpenAlex or arXiv, so no reference in the paper is made up.

Reads paper/refs_candidates.tsv, checks each entry against doi.org, OpenAlex or arXiv,
and writes paper/refs_raw.bib, paper/refs_check.csv and an abstract list for reading.
paper/references.bib is the APA version of those records, corrected by hand, so this script never overwrites it.
Stdlib only on purpose: it has to run before the project venv exists.
"""
import csv
import difflib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "hormuz-tanker-flows-bibcheck/0.1"}
MIN_RATIO = 0.85  # below this the title is probably a different paper, so a human looks at it



def clean(bib):
    """Crossref sends HTML in some titles and spells months out, and biber wants plain LaTeX and jan..dec."""
    bib = re.sub(r"month=([A-Za-z]+)", lambda m: "month=" + m.group(1)[:3].lower(), bib)
    bib = bib.replace("&amp;", r"\&")
    return re.sub(r"</?i>", "", bib)  # Crossref italics land on whole subtitles, which is wrong for a title

def get(url, accept=None):
    headers = dict(UA)
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower().replace("-", " ")).strip()


def ratio(a, b):
    a, b = norm(a), norm(b)
    # The candidate list often holds only the head of a long title, so compare that much.
    return difflib.SequenceMatcher(None, a, b[: len(a) + 5]).ratio()


def openalex_abstract(work):
    inv = work.get("abstract_inverted_index") or {}
    words = sorted((pos, w) for w, ps in inv.items() for pos in ps)
    return " ".join(w for _, w in words)


def bib_from_doi(doi, key):
    bib = get("https://doi.org/" + urllib.parse.quote(doi), accept="application/x-bibtex").strip()
    return re.sub(r"^@(\w+)\{[^,]*,", lambda m: "@%s{%s," % (m.group(1).lower(), key), bib, count=1)


def authors(w):
    return " and ".join(a["author"]["display_name"] for a in w.get("authorships", []))


def fill_gaps(bib, w):
    """Crossref leaves author and title out of some books and chapters, so those two come from OpenAlex."""
    add = [] if re.search(r"\btitle\s*=", bib) else ["title={%s}" % w["title"]]
    add += [] if re.search(r"\bauthor\s*=", bib) else ["author={%s}" % authors(w)]
    return re.sub(r"^(@\w+\{[^,]+,)", lambda m: m.group(1) + " " + ", ".join(add) + ",", bib, count=1) if add else bib


def bib_from_openalex(w, key):
    venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
    kind = "book" if w.get("type") == "book" else "article"
    field = "publisher" if kind == "book" else "journal"
    return "@%s{%s,\n  title = {%s},\n  author = {%s},\n  year = {%s},\n  %s = {%s}\n}" % (
        kind, key, w["title"], authors(w), w.get("publication_year", ""), field, venue)


def bib_from_arxiv(arxiv_id, key):
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(get("http://export.arxiv.org/api/query?id_list=" + arxiv_id))
    e = root.find("a:entry", ns)
    title = " ".join(e.find("a:title", ns).text.split())
    authors = " and ".join(a.find("a:name", ns).text for a in e.findall("a:author", ns))
    year = e.find("a:published", ns).text[:4]
    summary = " ".join(e.find("a:summary", ns).text.split())
    bib = "@misc{%s,\n  title = {%s},\n  author = {%s},\n  year = {%s},\n  eprint = {%s},\n  archivePrefix = {arXiv}\n}" % (
        key, title, authors, year, arxiv_id)
    return bib, title, summary


def check(row):
    key, kind, ident, expected = row["key"], row["kind"], row["id"], row["expected_title"]
    if kind == "arxiv":
        bib, title, abstract = bib_from_arxiv(ident, key)
        return bib, title, ident, abstract
    if kind == "doi":
        w = json.loads(get("https://api.openalex.org/works/doi:" + urllib.parse.quote(ident)))
        return fill_gaps(bib_from_doi(ident, key), w), w["title"], ident, openalex_abstract(w)
    hits = json.loads(get("https://api.openalex.org/works?per-page=5&search=" + urllib.parse.quote(expected)))["results"]
    if not hits:
        raise LookupError("no OpenAlex hit")
    w = max(hits, key=lambda h: ratio(expected, h.get("title") or ""))
    doi = (w.get("doi") or "").replace("https://doi.org/", "")
    bib = fill_gaps(bib_from_doi(doi, key), w) if doi else bib_from_openalex(w, key)
    return bib, w.get("title") or "", doi, openalex_abstract(w)


def main():
    rows = list(csv.DictReader(open(ROOT / "paper/refs_candidates.tsv", encoding="utf-8"), delimiter="\t"))
    bibs, report, notes = [], [], []
    for row in rows:
        try:
            bib, found, ident, abstract = check(row)
            r = ratio(row["expected_title"], found)
            status = "ok" if r >= MIN_RATIO else "title-mismatch"
        except Exception as exc:  # one dead source must not kill the run; it shows up in the report
            bib, found, ident, abstract, r, status = "", "", row["id"], "", 0.0, "error: %s" % exc
        report.append({"key": row["key"], "status": status, "ratio": round(r, 3), "found_title": found, "id": ident})
        if status == "ok":
            bibs.append(clean(bib))
            notes.append((row["key"], found, row["note"], abstract))
        print("%-18s %-16s %.2f %s" % (row["key"], status[:16], r, found[:70]), flush=True)
        time.sleep(0.3)  # stay polite with the free APIs

    with open(ROOT / "paper/refs_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    errors = [r for r in report if r["status"].startswith("error")]
    if errors:
        # Probably the wifi died. Keep the old refs_raw.bib rather than drop real papers from it.
        print("\n%d lookups failed, refs_raw.bib left untouched; see refs_check.csv" % len(errors))
        return 1
    (ROOT / "paper/refs_raw.bib").write_text("\n\n".join(bibs) + "\n", encoding="utf-8")
    out = ROOT.parents[1] / "Research" / "Hormuz Tanker Flows" / "Reading List.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Reading list, Hormuz tanker flows\n", "Abstracts pulled from OpenAlex and arXiv. Read before citing.\n"]
    for key, title, note, abstract in notes:
        lines.append("## %s: %s\nWhy: %s\n\n%s\n" % (key, title, note, abstract or "(no abstract in OpenAlex)"))
    out.write_text("\n".join(lines), encoding="utf-8")
    bad = [r for r in report if r["status"] != "ok"]
    print("\n%d ok, %d need a look" % (len(report) - len(bad), len(bad)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
