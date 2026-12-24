"""Download the official pages and store them as dated Markdown (`visa-rag fetch`).

Needs the `fetch` dependency group. The corpus is committed, so you only run this to refresh it.
Run `pytest tests/test_golden.py` afterwards: it lists every gold label the new text no longer supports.
"""

import hashlib
import io
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag

OGL = "Open Government Licence v3.0"
IND = "Reuse allowed with source mention (ind.nl/en/proclaimer)"
CC_BY = "CC BY 4.0 (European Union)"

IND_PAGES = {
    "nl-required-amounts": "required-amounts-income-requirements",
    "nl-fees": "fees-costs-of-an-application",
    "nl-sponsor-obligations": "obligations-of-sponsor-and-recognised-sponsor",
    "nl-apply-recognition": "residence-permits/work/apply-for-recognition-as-sponsor",
    "nl-recognition-withdrawal": "suspension-and-withdrawal-of-recognition-as-sponsor",
    "nl-report-changes": "report-changes-in-situation",
    "nl-hsm-checklist": "checklist-documents-online-application-highly-skilled-migrant",
}
IND_BROCHURE = "https://ind.nl/en/forms/3072.pdf"
EU_PAGE = (
    "https://home-affairs.ec.europa.eu/policies/migration-and-asylum/eu-immigration-portal/eu-blue-card_en"
)
UK_API = "https://www.gov.uk/api/content/skilled-worker-visa"


NOISE = re.compile(
    r"(Expand all|Show details Hide details|00:00|Last update:.*|\d{1,2} \w+ 20\d\d|Start now|Apply now|"
    r"Download video|Transcribed text)",
)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub("[\u200b\u200c\u200d\ufeff\u00ad]", "", text)).strip()


def table_to_lines(table: Tag) -> list[str]:
    """One self-contained line per row: `row label - column: value; column: value`."""
    rows = [[clean(c.get_text(" ")) for c in tr.find_all(["th", "td"])] for tr in table.find_all("tr")]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    has_header = bool(table.find("thead")) or all(
        c.name == "th" for c in table.find("tr").find_all(["th", "td"])
    )
    if not has_header or len(rows) == 1:
        return ["- " + ": ".join(c for c in r if c) for r in rows]
    head = rows[0]
    lines = []
    for row in rows[1:]:
        cells = [f"{h}: {c}" if h else c for h, c in zip(head[1:], row[1:], strict=False) if c]
        lines.append(f"- {row[0]} - " + "; ".join(cells))
    return lines


def html_to_markdown(root: Tag) -> str:
    out: list[str] = []

    def walk(node: Tag) -> None:
        inline: list[str] = []

        def flush() -> None:
            text = clean("".join(inline))
            inline.clear()
            if text and not NOISE.fullmatch(text):
                out.append(text)

        for child in node.children:
            if isinstance(child, NavigableString):
                if type(child) is NavigableString:
                    inline.append(str(child))
                continue
            if child.name in ("script", "style", "svg", "nav", "form", "button", "noscript", "img"):
                continue
            if re.fullmatch(r"h[1-6]", child.name):
                flush()
                if text := clean(child.get_text(" ")):
                    out.append("#" * int(child.name[1]) + " " + text)
            elif child.name in ("ul", "ol"):
                flush()
                bullets: list[str] = []
                for li in child.find_all("li", recursive=False):
                    text = clean(li.get_text(" "))
                    if len(text.split()) > 60 and li.find(["p", "ul", "table", "h3", "h4", "h5"]):
                        out.append("\n".join(bullets))  # an accordion panel, not a bullet
                        bullets = []
                        walk(li)
                    elif text:
                        bullets.append(f"- {text}")
                out.append("\n".join(bullets))
            elif child.name == "table":
                flush()
                out.append("\n".join(table_to_lines(child)))
            elif child.name == "br":
                inline.append(" ")
            elif child.name in ("a", "strong", "b", "em", "i", "span", "abbr", "sup", "sub", "u"):
                inline.append(child.get_text())
            else:
                flush()
                walk(child)
        flush()

    walk(root)
    return "\n\n".join(b for b in out if b.strip())


def pdf_to_markdown(data: bytes) -> str:
    """Headings are recognised by font: 14-18pt bold, or an 8pt bold line at the left margin."""
    import pdfplumber

    out: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            tables = page.find_tables()
            boxes = [t.bbox for t in tables]
            pending = {i: t for i, t in enumerate(tables)}
            last_bottom = bullet_x = 0.0
            for line in page.extract_text_lines(return_chars=True):
                hit = next((i for i, b in enumerate(boxes) if b[1] - 1 <= line["top"] <= b[3] + 1), None)
                if hit is not None:
                    if table := pending.pop(hit, None):
                        rows = [[clean(c or "") for c in r] for r in table.extract()]
                        for row in rows[1:]:
                            cells = [f"{h}: {c}" for h, c in zip(rows[0][1:], row[1:], strict=False) if c]
                            out.append(f"- {row[0]} - " + "; ".join(cells))
                    continue
                text, first = clean(line["text"]), line["chars"][0]
                bold = all("Bold" in c["fontname"] for c in line["chars"] if c["text"].strip())
                gap = line["top"] - last_bottom
                last_bottom = line["bottom"]
                if first["size"] < 7.5 or re.fullmatch(r"\d+", text):
                    continue
                if bold and first["size"] > 10:
                    level = "# " if first["size"] > 16 else "## "
                    if out and out[-1].startswith(level) and gap < 14:
                        out[-1] += " " + text
                    else:
                        out.append(level + text)
                elif bold:
                    out.append("### " + text)
                elif (
                    first["text"] in "•\uf0b7"
                    or "Symbol" in first["fontname"]
                    or "Wingdings" in first["fontname"]
                ):
                    out.append("- " + clean(text.lstrip("•\uf0b7\uf0a7§▪ ")))
                    bullet_x = line["chars"][1]["x0"]
                elif (
                    out
                    and not out[-1].startswith("#")
                    and gap < 5
                    and not (out[-1].startswith("- ") and line["x0"] < bullet_x - 3)
                ):
                    out[-1] += " " + text
                else:
                    out.append(text)
    return re.sub(r"(^- .*)\n\n(?=- )", r"\1\n", "\n\n".join(out), flags=re.M)


def iso(date: str) -> str:
    return datetime.strptime(date, "%d %B %Y").date().isoformat()


def write(folder: Path, doc_id: str, title: str, url: str, licence: str, updated: str, body: str) -> None:
    meta = {
        "id": doc_id,
        "title": title,
        "url": url,
        "licence": licence,
        "retrieved": datetime.now(UTC).date().isoformat(),
        "source_updated": updated or "not stated",
        "sha256": hashlib.sha256(body.encode()).hexdigest()[:16],
    }
    head = "\n".join(f"{k}: {v}" for k, v in meta.items())
    (folder / f"{doc_id}.md").write_text(f"---\n{head}\n---\n\n{body}\n", encoding="utf-8")
    print(f"{doc_id:32} {len(body.split()):5} words  updated {meta['source_updated']}")


def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=60, headers={"User-Agent": "Mozilla/5.0"}) as http:

        def get(url: str) -> httpx.Response:
            response = http.get(url).raise_for_status()
            time.sleep(1)
            return response

        guide = get(UK_API).json()
        for part in guide["details"]["parts"]:
            write(
                folder,
                f"uk-{part['slug']}",
                f"UK Skilled Worker visa: {part['title']}",
                f"https://www.gov.uk/skilled-worker-visa/{part['slug']}",
                OGL,
                guide["updated_at"][:10],
                html_to_markdown(BeautifulSoup(part["body"], "html.parser")),
            )

        for doc_id, path in IND_PAGES.items():
            url = f"https://ind.nl/en/{path}"
            main = BeautifulSoup(get(url).text, "html.parser").find("main")
            title = clean(main.find("h1").get_text(" "))
            updated = re.search(r"Last update:\s*(\d+ \w+ \d{4})", main.get_text(" "))
            body = html_to_markdown(main)
            write(folder, doc_id, f"IND: {title}", url, IND, iso(updated[1]) if updated else "", body)

        pdf = get(IND_BROCHURE).content
        import pdfplumber

        with pdfplumber.open(io.BytesIO(pdf)) as doc:
            stamp = doc.metadata["ModDate"][2:10]
        write(
            folder,
            "nl-hsm-brochure",
            "IND: Residence permit for work as a highly skilled migrant (brochure 3072)",
            IND_BROCHURE,
            IND,
            f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}",
            pdf_to_markdown(pdf),
        )

        page = BeautifulSoup(get(EU_PAGE).text, "html.parser")
        body = html_to_markdown(page.find("main"))
        write(folder, "eu-blue-card", "European Commission: EU Blue Card", EU_PAGE, CC_BY, "", body)
