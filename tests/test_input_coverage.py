"""Exercise the real file readers using only temporary documents."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from effort_predictor.common import PARSER_VERSION
from effort_predictor.parsing import NS, parse_document, parse_docx


def _docx(path, contents, image=False):
    with ZipFile(path, "w") as doc:
        doc.writestr("word/document.xml", f'<w:document xmlns:w="{NS["w"]}">'
                     f"<w:body>{contents}</w:body></w:document>")
        if image:
            doc.writestr("word/media/image1.png", b"image placeholder")


def _pdf(path, *kinds, password=None):
    writer = PdfWriter()
    for kind in kinds:
        page = writer.add_blank_page(width=612, height=792)
        if kind == "blank":
            continue
        resources = DictionaryObject()
        page[NameObject("/Resources")] = resources
        operators = b""
        if "text" in kind:
            font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                     NameObject("/Subtype"): NameObject("/Type1"),
                                     NameObject("/BaseFont"): NameObject("/Helvetica")})
            resources[NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
            operators += b"BT /F1 12 Tf 20 760 Td (Requirement) Tj ET\n"
        if "image" in kind:
            image = DecodedStreamObject()
            image.update({NameObject("/Type"): NameObject("/XObject"),
                          NameObject("/Subtype"): NameObject("/Image"),
                          NameObject("/Width"): NumberObject(1), NameObject("/Height"): NumberObject(1),
                          NameObject("/ColorSpace"): NameObject("/DeviceGray"),
                          NameObject("/BitsPerComponent"): NumberObject(8)})
            image.set_data(b"\x00")
            resources[NameObject("/XObject")] = DictionaryObject({NameObject("/Im"): writer._add_object(image)})
            operators += b"q 500 0 0 700 50 20 cm /Im Do Q\n"
        if "inline" in kind:
            operators += b"q BI /W 1 /H 1 /BPC 8 /CS /G ID \x00 EI Q\n"
        stream = DecodedStreamObject()
        stream.set_data(operators)
        page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    writer.write(path)


class InputCoverageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_docx_preserves_order_and_table_locations(self):
        path = self.root / "body.DOCX"
        _docx(path, "<w:p/><w:p><w:r><w:t>段落</w:t></w:r></w:p>"
              "<w:tbl><w:tr><w:tc><w:tcPr><w:gridSpan w:val='2'/></w:tcPr>"
              "<w:p><w:r><w:t>单元格</w:t></w:r></w:p></w:tc></w:tr></w:tbl>", image=True)
        result = parse_document(path)
        self.assertEqual(result, parse_docx(path))
        self.assertEqual([(b["block_id"], b["text"]) for b in result["blocks"]],
                         [("B0001", "段落"), ("B0002.R0.C0.P0", "单元格")])
        self.assertEqual(result["blocks"][1]["locator"]["grid_span"], 2)
        self.assertIn("images_unread_requires_ocr", result["issues"])
        self.assertFalse(result["images"][0]["ocr_used"])

    def test_empty_image_only_or_incomplete_docx_rejected(self):
        path = self.root / "body.docx"
        for image, reason in ((False, "没有解析"), (True, "OCR")):
            _docx(path, "<w:p/>", image=image)
            with self.assertRaisesRegex(ValueError, reason):
                parse_document(path)

    def test_embedded_workbook_flags_unread_content(self):
        path = self.root / "requirements.docx"
        for text in ("现有正文", ""):
            with ZipFile(path, "w") as doc:
                doc.writestr("word/document.xml", f'<w:document xmlns:w="{NS["w"]}">'
                             f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>")
                doc.writestr("word/embeddings/worksheet1.xlsx", b"unread embedded file")
            if text:
                result = parse_document(path)
                self.assertEqual(result["blocks"][0]["text"], text)
                self.assertIn("embedded_objects_not_parsed", result["issues"])
            else:
                with self.assertRaisesRegex(ValueError, "内嵌工作簿"):
                    parse_document(path)
        for entry in ("word/header.xml", "word/document.xml"):
            with ZipFile(path, "w") as doc:
                doc.writestr(entry, "<broken")
            with self.assertRaisesRegex(ValueError, "DOCX"):
                parse_document(path)

    def test_text_pdf_preserves_real_page_numbers(self):
        path = self.root / "body.PDF"
        _pdf(path, "text", "blank", "text")
        result = parse_document(path)
        self.assertEqual(result["source_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(result["parser_version"], PARSER_VERSION)
        self.assertEqual([(b["block_id"], b["text"]) for b in result["blocks"]],
                         [("P001.L0001", "Requirement"), ("P003.L0001", "Requirement")])
        self.assertEqual(result["blocks"][-1]["locator"], {"page_number": 3, "line": 1})
        self.assertIn("pdf_table_structure_requires_review", result["issues"])
        self.assertIn("pdf_blank_page:2", result["issues"])

    def test_image_only_page_never_silently_omitted(self):
        path = self.root / "scan.pdf"
        for pages, reason in ((["image"], "第 1 页.*OCR"), (["text", "image", "text"], "第 2 页.*OCR"),
                              (["inline", "text", "image"], "第 1, 3 页.*OCR")):
            with self.subTest(pages=pages):
                _pdf(path, *pages)
                with self.assertRaisesRegex(ValueError, reason):
                    parse_document(path)

    def test_pdf_image_with_text_keeps_text_and_flags_unread_parts(self):
        path = self.root / "mixed.pdf"
        _pdf(path, "text+image", "text+inline")
        result = parse_document(path)
        self.assertEqual(len(result["blocks"]), 2)
        self.assertEqual([im["image_id"] for im in result["images"]], ["PDF-P001", "PDF-P002"])
        self.assertFalse(any(im["ocr_used"] for im in result["images"]))
        self.assertIn("images_unread_requires_ocr", result["issues"])

    def test_encrypted_empty_and_long_pdf_rejected(self):
        path = self.root / "body.pdf"
        _pdf(path, "text", password="locked")
        with self.assertRaisesRegex(ValueError, "密码"):
            parse_document(path)
        _pdf(path, "blank")
        with self.assertRaisesRegex(ValueError, "没有可提取"):
            parse_document(path)
        _pdf(path, *(["blank"] * 201))
        with self.assertRaisesRegex(ValueError, "200"):
            parse_document(path)

    def test_unsupported_corrupt_or_empty_sources_rejected(self):
        for suffix, contents in ((".doc", b"test"), (".xlsx", b"test"), (".docx", b"broken"),
                                 (".xml", b"<req_document>"), (".pdf", b"%PDF-1.4\nbroken"),
                                 (".txt", b"\xff"), (".md", b"  \n")):
            with self.subTest(suffix=suffix):
                path = self.root / ("bad" + suffix)
                path.write_bytes(contents)
                with self.assertRaises(ValueError):
                    parse_document(path)

    def test_direct_docx_reader_enforces_same_size_limit(self):
        path = self.root / "big.docx"
        with path.open("wb") as stream:
            stream.truncate(25 * 1024 * 1024 + 1)
        for parser in (parse_docx, parse_document):
            with self.assertRaisesRegex(ValueError, "25MiB"):
                parser(path)
