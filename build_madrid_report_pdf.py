"""Собрать PDF-версию отчёта из README.md через headless Chromium/Edge.

Запуск: py build_madrid_report_pdf.py. Требуется установленный Microsoft Edge,
Google Chrome или Chromium; Python-зависимости не нужны. Markdown
преобразуется в HTML встроенным конвертером (заголовки, таблицы, списки,
ссылки, изображения, блоки кода), после чего браузер печатает его в
output/pdf/madrid_traffic_lab3.pdf.
"""

import html
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import urljoin


README_FILENAME = "README.md"
OUTPUT_PDF = Path("output") / "pdf" / "madrid_traffic_lab3.pdf"
REPOSITORY_FILES = "https://github.com/Dojyaa-n/madrid-traffic-h3-lab3/blob/main/"


def browser_candidates():
    candidates = []
    for variable in ("EGM_BROWSER", "CHROME_BIN", "EDGE_BIN"):
        value = os.environ.get(variable)
        if value:
            candidates.append(value)
    if os.name == "nt":
        for base in (
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("LOCALAPPDATA", ""),
        ):
            if not base:
                continue
            for relative in (
                r"Microsoft\Edge\Application\msedge.exe",
                r"Google\Chrome\Application\chrome.exe",
            ):
                candidates.append(str(Path(base) / relative))
    for name in (
        "msedge", "microsoft-edge", "google-chrome", "google-chrome-stable",
        "chromium", "chromium-browser", "chrome",
    ):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    return candidates


def find_browser():
    seen = set()
    for candidate in browser_candidates():
        path = Path(candidate)
        if path.exists() and str(path) not in seen:
            seen.add(str(path))
            return path
    raise FileNotFoundError(
        "Не найден Edge/Chrome/Chromium. Укажите путь через переменную EGM_BROWSER."
    )


def parse_reference_links(lines):
    links = {}
    remaining = []
    pattern = re.compile(r"^\[([^\]]+)\]:\s*(\S+)\s*$")
    for line in lines:
        match = pattern.match(line)
        if match:
            links[match.group(1).strip().lower()] = match.group(2).strip()
        else:
            remaining.append(line)
    return links, remaining


def inline_markdown(text, references):
    placeholders = {}

    def stash(value):
        key = f"\x00{len(placeholders)}\x00"
        placeholders[key] = value
        return key

    text = html.escape(text, quote=False)
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "\u202f", text)
    text = re.sub(
        r"`([^`]+)`",
        lambda match: stash(f"<code>{match.group(1)}</code>"),
        text,
    )
    text = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        lambda match: stash(
            f'<img src="{html.escape(match.group(2), quote=True)}" '
            f'alt="{html.escape(match.group(1), quote=True)}">'
        ),
        text,
    )

    def inline_link(match):
        label, url = match.group(1), match.group(2)
        href = html.escape(urljoin(REPOSITORY_FILES, html.unescape(url)), quote=True)
        return stash(f'<a href="{href}">{label}</a>')

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", inline_link, text)

    def reference_link(match):
        label, key = match.group(1), match.group(2).strip().lower()
        url = references.get(key)
        if not url:
            return match.group(0)
        href = html.escape(url, quote=True)
        return stash(f'<a href="{href}">{label}</a>')

    text = re.sub(r"\[([^\]]+)\]\[([^\]]+)\]", reference_link, text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)
    for key, value in placeholders.items():
        text = text.replace(key, value)
    return text


def split_table_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def alignment_class(separator_cell):
    cell = separator_cell.strip()
    if cell.endswith(":") and cell.startswith(":"):
        return "center"
    if cell.endswith(":"):
        return "right"
    return "left"


def convert_markdown(text):
    lines = text.splitlines()
    references, lines = parse_reference_links(lines)
    output = []
    paragraph = []
    list_items = []
    table_lines = []
    in_code = False
    code_lines = []

    def flush_paragraph():
        if paragraph:
            output.append(
                "<p>" + inline_markdown(" ".join(paragraph), references) + "</p>"
            )
            paragraph.clear()

    def flush_list():
        if list_items:
            output.append(
                "<ul>" + "".join(
                    "<li>" + inline_markdown(item, references) + "</li>"
                    for item in list_items
                ) + "</ul>"
            )
            list_items.clear()

    def flush_table():
        if not table_lines:
            return
        header = split_table_row(table_lines[0])
        separator = split_table_row(table_lines[1]) if len(table_lines) > 1 else []
        aligns = [alignment_class(cell) for cell in separator]
        body = [split_table_row(line) for line in table_lines[2:]]
        parts = ["<table><thead><tr>"]
        for index, cell in enumerate(header):
            align = aligns[index] if index < len(aligns) else "left"
            parts.append(
                f'<th class="{align}">'
                + inline_markdown(cell, references) + "</th>"
            )
        parts.append("</tr></thead><tbody>")
        for row in body:
            parts.append("<tr>")
            for index, cell in enumerate(row):
                align = aligns[index] if index < len(aligns) else "left"
                parts.append(
                    f'<td class="{align}">'
                    + inline_markdown(cell, references) + "</td>"
                )
            parts.append("</tr>")
        parts.append("</tbody></table>")
        output.append("".join(parts))
        table_lines.clear()

    for line in lines:
        stripped = line.strip()
        if in_code:
            if stripped.startswith("```"):
                output.append(
                    "<pre><code>" + html.escape("\n".join(code_lines)) + "</code></pre>"
                )
                code_lines.clear()
                in_code = False
            else:
                code_lines.append(line)
            continue
        if stripped.startswith("```"):
            flush_paragraph()
            flush_list()
            flush_table()
            in_code = True
            continue
        if not stripped:
            flush_paragraph()
            flush_list()
            flush_table()
            continue
        if stripped == "<!-- pagebreak -->":
            flush_paragraph()
            flush_list()
            flush_table()
            output.append('<div class="pagebreak"></div>')
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            flush_list()
            table_lines.append(stripped)
            continue
        if stripped.startswith(("- ", "* ")):
            flush_paragraph()
            flush_table()
            list_items.append(stripped[2:].strip())
            continue
        heading = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if heading:
            flush_paragraph()
            flush_list()
            flush_table()
            level = len(heading.group(1))
            output.append(
                f"<h{level}>" + inline_markdown(heading.group(2), references)
                + f"</h{level}>"
            )
            continue
        image = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if image:
            flush_paragraph()
            flush_list()
            flush_table()
            src = html.escape(image.group(2), quote=True)
            alt = html.escape(image.group(1), quote=True)
            output.append(f'<figure><img src="{src}" alt="{alt}"></figure>')
            continue
        paragraph.append(stripped)
    flush_paragraph()
    flush_list()
    flush_table()
    if in_code:
        raise ValueError("Unclosed code block in README.md")
    return "\n".join(output)


STYLE = """
@page { size: A4; margin: 14mm 15mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  margin: 0; color: #1b2a38; font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
  font-size: 10pt; line-height: 1.42;
}
h1 { font-size: 23pt; line-height: 1.16; color: #152c42; margin: 0 0 8pt; }
h2 {
  font-size: 15pt; color: #152c42; margin: 18pt 0 7pt; padding-bottom: 3pt;
  border-bottom: 1.5pt solid #c9d5df; break-after: avoid;
}
h3 { font-size: 11.5pt; color: #1f3c57; margin: 13pt 0 5pt; break-after: avoid; }
p { margin: 5pt 0 7pt; text-align: justify; }
p:has(+ table) { break-after: avoid; }
ul { margin: 5pt 0 8pt; padding-left: 18pt; }
li { margin: 3pt 0; }
a { color: #17619c; text-decoration: none; word-break: break-word; }
code {
  font-family: Consolas, "DejaVu Sans Mono", monospace; font-size: 8.8pt;
  background: #eef3f7; padding: 1pt 3pt; border-radius: 2pt;
}
pre {
  background: #f3f6f9; border: 0.7pt solid #d5dfe7; border-radius: 4pt;
  padding: 8pt 10pt; margin: 7pt 0 9pt; white-space: pre-wrap; break-inside: avoid;
}
pre code { background: transparent; padding: 0; font-size: 8.6pt; }
table {
  width: 100%; border-collapse: collapse; margin: 6pt 0 10pt;
  font-size: 8.7pt; break-inside: auto;
}
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td {
  border: 0.6pt solid #cfdae3; padding: 4pt 5pt; vertical-align: top;
  line-height: 1.34;
}
th { background: #eaf0f5; color: #152c42; font-weight: 600; }
td.right, th.right { text-align: right; }
td.center, th.center { text-align: center; }
figure { margin: 9pt 0 4pt; text-align: center; break-inside: avoid; break-after: avoid; }
figure img { max-width: 100%; max-height: 225mm; }
.pagebreak { break-after: page; page-break-after: always; }
"""


def build_html(markdown_text, base_uri):
    body = convert_markdown(markdown_text)
    return (
        "<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'>"
        f"<base href=\"{html.escape(base_uri, quote=True)}\">"
        "<title>Лабораторная работа 3 — прогноз интенсивности движения в Мадриде</title>"
        f"<style>{STYLE}</style></head><body>{body}</body></html>"
    )


def print_pdf(browser, html_path, pdf_path, profile_dir):
    command = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-extensions",
        "--no-first-run",
        f"--user-data-dir={profile_dir}",
        f"--print-to-pdf={pdf_path}",
        "--no-pdf-header-footer",
        html_path.as_uri(),
    ]
    created = subprocess.run(
        command, capture_output=True, text=True, timeout=180, check=False
    )
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError(
            "Браузер не создал PDF.\n"
            + f"Код возврата: {created.returncode}\n"
            + created.stdout[-2000:] + "\n" + created.stderr[-2000:]
        )


def main():
    root = Path(__file__).resolve().parent
    markdown_text = (root / README_FILENAME).read_text(encoding="utf-8")
    document = build_html(markdown_text, root.as_uri() + "/")
    browser = find_browser()
    output_pdf = root / OUTPUT_PDF
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix="madrid-pdf-") as workdir:
        work = Path(workdir)
        html_path = work / "report.html"
        html_path.write_text(document, encoding="utf-8")
        pdf_path = work / OUTPUT_PDF.name
        print_pdf(browser, html_path, pdf_path, work / "browser-profile")
        pdf_path.replace(output_pdf)
    print(output_pdf)


if __name__ == "__main__":
    main()
