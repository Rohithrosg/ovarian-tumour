"""Turn the plain-text patient report into a real Word document (.docx), no extra library needed.

A .docx file is a zip of small XML files, so it is written with the standard library only.
Research prototype. Not a medical diagnosis.
"""
from __future__ import annotations

import io
import re
import zipfile
from xml.sax.saxutils import escape

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
DISCLAIMER = "Research prototype. Not a medical diagnosis."

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.'
    'wordprocessingml.document.main+xml"/>'
    '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.'
    'wordprocessingml.styles+xml"/></Types>')

_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
    'officeDocument" Target="word/document.xml"/></Relationships>')

_DOC_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
    'styles" Target="styles.xml"/></Relationships>')

_STYLES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    f'<w:styles xmlns:w="{_W}">'
    '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
    '<w:sz w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="120"/></w:pPr>'
    '</w:pPrDefault></w:docDefaults>'
    '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
    '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/>'
    '<w:pPr><w:spacing w:after="60"/></w:pPr><w:rPr><w:b/><w:color w:val="1E3A8A"/><w:sz w:val="40"/></w:rPr>'
    '</w:style>'
    '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>'
    '<w:pPr><w:keepNext/><w:spacing w:before="280" w:after="80"/></w:pPr>'
    '<w:rPr><w:b/><w:color w:val="1E3A8A"/><w:sz w:val="28"/></w:rPr></w:style>'
    '<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/>'
    '<w:tblPr><w:tblBorders>'
    '<w:top w:val="single" w:sz="4" w:color="BFC7D5"/><w:left w:val="single" w:sz="4" w:color="BFC7D5"/>'
    '<w:bottom w:val="single" w:sz="4" w:color="BFC7D5"/><w:right w:val="single" w:sz="4" w:color="BFC7D5"/>'
    '<w:insideH w:val="single" w:sz="4" w:color="BFC7D5"/><w:insideV w:val="single" w:sz="4" w:color="BFC7D5"/>'
    '</w:tblBorders><w:tblCellMar><w:left w:w="100" w:type="dxa"/><w:right w:w="100" w:type="dxa"/>'
    '</w:tblCellMar></w:tblPr></w:style></w:styles>')


def _run(text: str, bold=False, italic=False, color: str | None = None, size: int | None = None) -> str:
    pr = ""
    if bold:
        pr += "<w:b/>"
    if italic:
        pr += "<w:i/>"
    if color:
        pr += f'<w:color w:val="{color}"/>'
    if size:
        pr += f'<w:sz w:val="{size}"/>'
    rpr = f"<w:rPr>{pr}</w:rPr>" if pr else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def _para(runs: str, style: str | None = None) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{ppr}{runs}</w:p>"


def _table(rows: list[tuple[str, str]]) -> str:
    cell = ('<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shade}</w:tcPr>'
            '<w:p><w:pPr><w:spacing w:after="40"/></w:pPr>{run}</w:p></w:tc>')
    out = ['<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="9000" w:type="dxa"/></w:tblPr>'
           '<w:tblGrid><w:gridCol w:w="4200"/><w:gridCol w:w="4800"/></w:tblGrid>']
    for k, v in rows:
        out.append("<w:tr>"
                   + cell.format(w=4200, shade='<w:shd w:val="clear" w:color="auto" w:fill="EEF2FA"/>',
                                 run=_run(k, bold=True))
                   + cell.format(w=4800, shade="", run=_run(v))
                   + "</w:tr>")
    out.append("</w:tbl>")
    return "".join(out) + _para("")


def _split_row(line: str) -> tuple[str, str]:
    """'HE4        47.56' or 'Label:     value' or 'Missing features: none' -> (label, value)."""
    m = re.split(r"\s{2,}", line.strip(), maxsplit=1)
    if len(m) == 2:
        return m[0].rstrip(":"), m[1]
    if ": " in line:
        a, b = line.split(": ", 1)
        return a.strip(), b.strip()
    return line.strip(), ""


def report_to_docx(text: str) -> bytes:
    """Build the Word document from the text report made by patient_report()."""
    body: list[str] = [_para(_run("Ovarian tumour risk report", size=40, bold=True, color="1E3A8A"), "Title"),
                       _para(_run(DISCLAIMER, bold=True, color="B91C1C"))]
    section: str | None = None
    rows: list[tuple[str, str]] = []

    def flush():
        nonlocal rows
        if rows:
            body.append(_table(rows))
            rows = []

    for raw in text.splitlines():
        line = raw.rstrip()
        s = line.strip()
        if not s or set(s) <= {"=", "-"}:
            continue
        if s.startswith("OVARIAN TUMOUR RISK REPORT"):
            continue
        if s.startswith("PATIENT:"):
            flush()
            body.append(_para(_run("Patient", bold=True, size=28, color="1E3A8A"), "Heading1"))
            body.append(_para(_run(s.split(":", 1)[1].strip(), bold=True)))
            section = "markers"
            body.append(_para(_run("Key test values", italic=True)))
        elif s == "MODEL ANALYSIS":
            flush()
            body.append(_para(_run("Model analysis", bold=True, size=28, color="1E3A8A"), "Heading1"))
            section = "model"
        elif s.startswith(("FINAL RESULT:", "SCREEN RESULT:")):
            flush()
            if section != "result":
                body.append(_para(_run("Result", bold=True, size=28, color="1E3A8A"), "Heading1"))
                section = "result"
            label, value = s.split(":", 1)
            body.append(_para(_run(label.title() + ": ", bold=True) + _run(value.strip(), bold=True,
                                                                           color="1E3A8A")))
        elif s.startswith("(Recorded label"):
            body.append(_para(_run(s, italic=True)))
        elif s == DISCLAIMER:
            flush()
            body.append(_para(_run(DISCLAIMER, bold=True, color="B91C1C")))
        elif section in ("markers", "model"):
            rows.append(_split_row(s))
        else:
            body.append(_para(_run(s)))
    flush()
    doc = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           f'<w:document xmlns:w="{_W}"><w:body>{"".join(body)}'
           '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
           '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="708" '
           'w:footer="708" w:gutter="0"/></w:sectPr></w:body></w:document>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CONTENT_TYPES)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("word/document.xml", doc)
        z.writestr("word/_rels/document.xml.rels", _DOC_RELS)
        z.writestr("word/styles.xml", _STYLES)
    return buf.getvalue()
