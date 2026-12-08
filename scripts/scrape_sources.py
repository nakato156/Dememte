#!/usr/bin/env python3
"""
Download source PDFs referenced in hallazgos/fuentes and convert them to Markdown.

The script intentionally uses only the Python standard library for crawling and
downloading. PDF text extraction uses system tools when available, preferring
`pdftotext` and falling back to `mutool`.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urljoin, urlparse
from urllib.request import Request, urlopen


USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
)
URL_RE = re.compile(r"https?://[^\s)>\]]+")
ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(?:v\d+)?")
KNOWN_PDF_URLS = {
    "extracting_and_composing_robust_features_with_denoising_autoencoders": [
        "https://www.cs.toronto.edu/~larocheh/publications/icml-2008-denoising-autoencoders.pdf",
    ],
    "borrowing_treasures_from_the_wealthy": [
        "https://arxiv.org/pdf/1702.08690.pdf",
        "https://openaccess.thecvf.com/content_cvpr_2017/papers/Ge_Borrowing_Treasures_From_CVPR_2017_paper.pdf",
    ],
    "curriculum_learning": [
        "https://icml.cc/2009/papers/119.pdf",
    ],
    "curriculum_learning_a_survey": [
        "https://arxiv.org/pdf/2101.10382.pdf",
    ],
    "datasheets_for_datasets": [
        "https://www.microsoft.com/en-us/research/uploads/prod/2019/01/1803.09010.pdf",
    ],
    "102_category_flower_dataset": [
        "https://www.robots.ox.ac.uk/~vgg/publications/2008/Nilsback08/nilsback08.pdf",
    ],
}


@dataclass
class SourceJob:
    source_file: Path
    title: str
    urls: list[str]


@dataclass
class Result:
    source_file: str
    title: str
    status: str
    pdf_url: str
    pdf_path: str
    md_path: str
    note: str


def slugify(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_")[:120] or "source"


def read_jobs(sources_dir: Path) -> list[SourceJob]:
    jobs: list[SourceJob] = []
    for path in sorted(sources_dir.glob("*.md")):
        if path.name.startswith("00_"):
            continue
        text = path.read_text(encoding="utf-8")
        title = next((line[2:].strip() for line in text.splitlines() if line.startswith("# ")), path.stem)
        urls = []
        for raw_url in URL_RE.findall(text):
            clean = raw_url.rstrip(".,;")
            if clean not in urls:
                urls.append(clean)
        jobs.append(SourceJob(source_file=path, title=title, urls=urls))
    return jobs


def read_bibliography_jobs(path: Path) -> list[SourceJob]:
    if not path.exists():
        return []

    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^###\s+", text)
    jobs: list[SourceJob] = []
    for block in blocks[1:]:
        lines = block.splitlines()
        if not lines:
            continue
        title = lines[0].strip()
        body = "\n".join(lines[1:])
        urls = []
        for raw_url in URL_RE.findall(body):
            clean = raw_url.rstrip(".,;")
            if clean not in urls:
                urls.append(clean)
        if urls:
            jobs.append(SourceJob(source_file=path, title=title, urls=urls))
    return jobs


def read_jsonl_jobs(path: Path) -> list[SourceJob]:
    if not path.exists():
        return []

    jobs_by_title: dict[str, SourceJob] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        title = row.get("source_title") or row.get("title") or row.get("id") or "source"
        url = row.get("source_url")
        if not url:
            continue
        job = jobs_by_title.setdefault(title, SourceJob(source_file=path, title=title, urls=[]))
        if url not in job.urls:
            job.urls.append(url)
    return list(jobs_by_title.values())


def collect_jobs(args: argparse.Namespace) -> list[SourceJob]:
    jobs: list[SourceJob] = []

    sources_dir = Path(args.sources_dir)
    if sources_dir.exists():
        jobs.extend(read_jobs(sources_dir))

    if args.bibliography:
        jobs.extend(read_bibliography_jobs(Path(args.bibliography)))

    if args.catalog_jsonl:
        jobs.extend(read_jsonl_jobs(Path(args.catalog_jsonl)))

    deduped: dict[str, SourceJob] = {}
    for job in jobs:
        key = slugify(job.title)
        target = deduped.setdefault(key, SourceJob(source_file=job.source_file, title=job.title, urls=[]))
        for url in job.urls:
            if url not in target.urls:
                target.urls.append(url)
    return list(deduped.values())


def request_url(url: str, timeout: int) -> tuple[bytes, str]:
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urlopen(req, timeout=timeout) as response:
        content_type = response.headers.get("content-type", "")
        return response.read(), content_type


def fetch_text(url: str, timeout: int) -> str:
    data, _ = request_url(url, timeout)
    return data.decode("utf-8", errors="replace")


def arxiv_pdf_url(url: str) -> str | None:
    parsed = urlparse(url)
    if "arxiv.org" not in parsed.netloc:
        return None
    match = ARXIV_ID_RE.search(parsed.path)
    if not match:
        return None
    return f"https://arxiv.org/pdf/{match.group(1)}.pdf"


def openreview_pdf_url(url: str) -> str | None:
    parsed = urlparse(url)
    if "openreview.net" not in parsed.netloc:
        return None
    paper_id = parse_qs(parsed.query).get("id", [None])[0]
    if not paper_id:
        return None
    return f"https://openreview.net/pdf?id={quote(paper_id)}"


def direct_pdf_url(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.path.lower().endswith(".pdf"):
        return url
    return None


def html_pdf_links(url: str, timeout: int) -> list[str]:
    try:
        text = fetch_text(url, timeout)
    except (HTTPError, URLError, TimeoutError, ValueError):
        return []

    links: list[str] = []
    for href in re.findall(r"""href=["']([^"']+\.pdf(?:\?[^"']*)?)["']""", text, flags=re.I):
        links.append(urljoin(url, html.unescape(href)))

    # Common CVF page convention:
    # /html/Name_paper.html links to ../papers/Name_paper.pdf
    if "openaccess.thecvf.com" in url:
        for href in re.findall(r"""href=["']([^"']+)["']""", text, flags=re.I):
            if "paper.pdf" in href.lower() or href.lower().endswith(".pdf"):
                links.append(urljoin(url, html.unescape(href)))

    unique = []
    for link in links:
        if link not in unique:
            unique.append(link)
    return unique


def jmlr_pdf_url(url: str) -> str | None:
    parsed = urlparse(url)
    if "jmlr.org" not in parsed.netloc or not parsed.path.endswith(".html"):
        return None
    # /papers/v22/20-303.html -> /papers/volume22/20-303/20-303.pdf
    match = re.match(r"/papers/v(\d+)/([^/]+)\.html", parsed.path)
    if not match:
        return None
    volume, paper = match.groups()
    return f"https://www.jmlr.org/papers/volume{volume}/{paper}/{paper}.pdf"


def candidate_pdf_urls(url: str, timeout: int, crawl_html: bool) -> list[str]:
    candidates: list[str] = []
    for candidate in (
        direct_pdf_url(url),
        arxiv_pdf_url(url),
        openreview_pdf_url(url),
        jmlr_pdf_url(url),
    ):
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    if crawl_html:
        for candidate in html_pdf_links(url, timeout):
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates


def looks_like_pdf(data: bytes, content_type: str) -> bool:
    return data.startswith(b"%PDF") or "application/pdf" in content_type.lower()


def download_pdf(urls: Iterable[str], output_path: Path, timeout: int, pause: float) -> tuple[str, str]:
    errors = []
    for url in urls:
        try:
            data, content_type = request_url(url, timeout)
            if not looks_like_pdf(data, content_type):
                errors.append(f"{url}: not a PDF ({content_type or 'unknown content-type'})")
                continue
            output_path.write_bytes(data)
            time.sleep(pause)
            return url, ""
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            errors.append(f"{url}: {exc}")
    return "", " | ".join(errors)


def markdown_from_text(title: str, source_url: str, text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.splitlines()]

    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(stripped)
    if current:
        paragraphs.append(" ".join(current))

    body = "\n\n".join(paragraphs)
    return f"# {title}\n\n- Fuente PDF: {source_url}\n\n---\n\n{body}\n"


def convert_pdf_to_markdown(pdf_path: Path, md_path: Path, title: str, source_url: str) -> str:
    text_path = md_path.with_suffix(".txt")
    if shutil.which("pdftotext"):
        cmd = ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf_path), str(text_path)]
    elif shutil.which("mutool"):
        cmd = ["mutool", "draw", "-F", "txt", "-o", str(text_path), str(pdf_path)]
    else:
        return "missing converter: install poppler-utils (pdftotext) or mupdf-tools (mutool)"

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as exc:
        return exc.stderr.strip() or str(exc)

    text = text_path.read_text(encoding="utf-8", errors="replace")
    md_path.write_text(markdown_from_text(title, source_url, text), encoding="utf-8")
    return ""


def run(args: argparse.Namespace) -> int:
    pdf_dir = Path(args.pdf_dir)
    md_dir = Path(args.md_dir)
    manifest_path = Path(args.manifest)

    pdf_dir.mkdir(parents=True, exist_ok=True)
    md_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    jobs = collect_jobs(args)
    if args.limit:
        jobs = jobs[: args.limit]

    results: list[Result] = []
    total = len(jobs)
    for index, job in enumerate(jobs, start=1):
        if args.verbose:
            print(f"[{index}/{total}] {job.title}", flush=True)
        slug = slugify(job.title)
        pdf_path = pdf_dir / f"{slug}.pdf"
        md_path = md_dir / f"{slug}.md"

        candidates: list[str] = []
        for candidate in KNOWN_PDF_URLS.get(slug, []):
            if candidate not in candidates:
                candidates.append(candidate)
        for url in job.urls:
            for candidate in candidate_pdf_urls(url, args.timeout, args.crawl_html):
                if candidate not in candidates:
                    candidates.append(candidate)

        if not candidates:
            results.append(
                Result(job.source_file.name, job.title, "skipped", "", "", "", "no PDF candidate found")
            )
            continue

        pdf_url = ""
        note = ""
        if pdf_path.exists() and not args.force:
            pdf_url = candidates[0]
        else:
            pdf_url, note = download_pdf(candidates, pdf_path, args.timeout, args.pause)

        if not pdf_url:
            results.append(Result(job.source_file.name, job.title, "error", "", "", "", note))
            continue

        convert_note = ""
        if not md_path.exists() or args.force:
            convert_note = convert_pdf_to_markdown(pdf_path, md_path, job.title, pdf_url)

        if convert_note:
            results.append(Result(job.source_file.name, job.title, "downloaded_no_markdown", pdf_url, str(pdf_path), "", convert_note))
        else:
            results.append(Result(job.source_file.name, job.title, "ok", pdf_url, str(pdf_path), str(md_path), note))

    write_manifest(results, manifest_path)
    print_summary(results, manifest_path)
    return 0


def write_manifest(results: list[Result], manifest_path: Path) -> None:
    if manifest_path.suffix.lower() == ".json":
        manifest_path.write_text(
            json.dumps([result.__dict__ for result in results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(Result.__dataclass_fields__.keys()))
        writer.writeheader()
        for result in results:
            writer.writerow(result.__dict__)


def print_summary(results: list[Result], manifest_path: Path) -> None:
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    print(f"manifest: {manifest_path}")
    if not results:
        print("no jobs found")
        return
    for status, count in sorted(counts.items()):
        print(f"{status}: {count}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-dir", default="hallazgos/fuentes")
    parser.add_argument("--bibliography", default="hallazgos/bibliografia_normalizada.md")
    parser.add_argument("--catalog-jsonl", default="")
    parser.add_argument("--pdf-dir", default="hallazgos/pdfs")
    parser.add_argument("--md-dir", default="hallazgos/markdown")
    parser.add_argument("--manifest", default="hallazgos/scrape_manifest.csv")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--pause", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--crawl-html", action="store_true", help="Crawl HTML pages to discover PDF links.")
    parser.add_argument("--verbose", action="store_true")
    return parser


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
