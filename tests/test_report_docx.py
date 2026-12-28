"""The downloadable report is a real Word document (.docx). Research prototype. Not a medical diagnosis."""
import io
import xml.etree.ElementTree as ET
import zipfile

from src.report_docx import DISCLAIMER, DOCX_MIME, report_to_docx

TEXT = """==================================================
OVARIAN TUMOUR RISK REPORT (research prototype)
==================================================

PATIENT: P0001 Test, record R001
--------------------------------------------------
HE4        89.81
Age        blank (missing)

MODEL ANALYSIS
--------------------------------------------------
Malignancy probability (main DNN, p):    75.3%
Thresholds: tau 0.50, s_max 0.195
Missing features: none

FINAL RESULT: FURTHER MEDICAL EVALUATION REQUIRED
SCREEN RESULT: RECHECK (positive = high risk, needs specialist follow-up; not a diagnosis)

Research prototype. Not a medical diagnosis.
=================================================="""


def _doc_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert z.testzip() is None
        names = set(z.namelist())
        assert {"[Content_Types].xml", "_rels/.rels", "word/document.xml", "word/styles.xml"} <= names
        root = ET.fromstring(z.read("word/document.xml"))      # well-formed XML
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    return "\n".join(t.text or "" for t in root.iter(ns + "t"))


def test_docx_is_a_valid_zip_with_the_report_content():
    text = _doc_text(report_to_docx(TEXT))
    for expected in ("Ovarian tumour risk report", "P0001 Test, record R001", "HE4", "89.81",
                     "Malignancy probability (main DNN, p)", "75.3%", "tau 0.50, s_max 0.195",
                     "FURTHER MEDICAL EVALUATION REQUIRED", "RECHECK"):
        assert expected in text, expected
    assert DISCLAIMER in text and text.count(DISCLAIMER) >= 2   # at the top and at the end


def test_docx_escapes_special_characters():
    data = report_to_docx("PATIENT: A & B <x>\n" + "-" * 10 + "\nHE4        1\n")
    assert "A & B <x>" in _doc_text(data)


def test_mime_type():
    assert DOCX_MIME.endswith("wordprocessingml.document")
