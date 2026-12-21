"""Text extraction with stable source locations. No OCR or office suite required."""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from .common import PARSER_VERSION

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
W = "{" + NS["w"] + "}"
SUPPORTED_DOCUMENT_SUFFIXES = frozenset((".docx", ".pdf", ".txt", ".md", ".xml"))
_SIZE_LIMIT = 25 * 1024 * 1024


def _read_source(path: Path) -> bytes:
    if path.stat().st_size > _SIZE_LIMIT:
        raise ValueError("首版文档不得超过25MiB。")
    return path.read_bytes()


def paragraph_text(node: ET.Element) -> str:
    parts = []
    for n in node.iter():
        if n.tag == W + "t":
            parts.append(n.text or "")
        elif n.tag in (W + "tab", W + "br", W + "cr"):
            parts.append(" " if n.tag == W + "tab" else "\n")
    return "".join(parts).strip()


def parse_docx(path: Path) -> dict:
    path = Path(path)
    if path.suffix.lower() != ".docx":
        raise ValueError("parse_docx 仅接收 .docx，其他格式请使用 parse_document。")
    try:
        return _extract_docx(_read_source(path))
    except (BadZipFile, ET.ParseError, LookupError, RuntimeError, ZlibError) as exc:
        raise ValueError("DOCX 正文无法读取，请检查文件是否损坏、加密或缺少 word/document.xml。") from exc


def _extract_docx(raw: bytes) -> dict:
    blocks, issues = [], []
    with ZipFile(BytesIO(raw)) as z:
        if sum(info.file_size for info in z.infolist()) > 100*1024*1024:
            raise ValueError('DOCX解压内容超过首版100MiB保护上限。')
        if z.getinfo('word/document.xml').file_size > _SIZE_LIMIT:
            raise ValueError('DOCX正文XML过大，请按完整业务章节拆分。')
        root = ET.fromstring(z.read("word/document.xml"))
        body = root.find("w:body", NS)
        if body is None:
            raise ValueError("DOCX 缺少正文。")
        for index, node in enumerate(body):
            base = f"B{index:04d}"
            if node.tag == W + "p":
                text = paragraph_text(node)
                if text:
                    blocks.append({"block_id": base, "kind": "paragraph", "text": text,
                                   "locator": {"body_index": index}})
            elif node.tag == W + "tbl":
                for ri, row in enumerate(node.findall("w:tr", NS)):
                    for ci, cell in enumerate(row.findall("w:tc", NS)):
                        span = cell.find("w:tcPr/w:gridSpan", NS)
                        merge = cell.find("w:tcPr/w:vMerge", NS)
                        for pi, p in enumerate(cell.findall("w:p", NS)):
                            text = paragraph_text(p)
                            if text:
                                blocks.append({"block_id": f"{base}.R{ri}.C{ci}.P{pi}",
                                               "kind": "table_cell", "text": text,
                                               "locator": {"body_index": index, "table_id": base,
                                                           "row": ri, "cell_index": ci, "paragraph": pi,
                                                           "grid_span": int(span.get(W + "val", "1")) if span is not None else 1,
                                                           "vertical_merge": (merge.get(W + "val", "continue") if merge is not None else None)}})
                        if cell.find("w:tbl", NS) is not None:
                            issues.append("nested_table_not_parsed")
            elif node.tag != W + "sectPr":
                issues.append("unsupported_body_element:" + node.tag.split("}")[-1])
        media = [{"image_id": f"IMG{i:03d}", "archive_path": n, "bytes": z.getinfo(n).file_size,
                  "state": "unknown", "ocr_used": False}
                 for i, n in enumerate(sorted(n for n in z.namelist() if n.startswith("word/media/")), 1)]
        if media:
            issues.append("images_unread_requires_ocr")
        embedded_objects = (any(n.startswith("word/embeddings/") and not n.endswith("/") for n in z.namelist())
                            or root.find(".//w:object", NS) is not None)
        if embedded_objects:
            issues.append("embedded_objects_not_parsed")
        if root.find(".//w:txbxContent", NS) is not None:
            issues.append("textbox_reading_order_requires_review")
        if root.find(".//w:ins", NS) is not None or root.find(".//w:del", NS) is not None:
            issues.append("tracked_changes_requires_review")
        if any(n.startswith(("word/header", "word/footer")) and n.endswith(".xml") for n in z.namelist()):
            issues.append("headers_footers_excluded")
    if not blocks:
        if embedded_objects:
            raise ValueError("DOCX 无可读取的正文，内嵌工作簿或附件请转为普通表格或文字。")
        if media:
            raise ValueError("DOCX 仅检测到图片，未提取到正文或表格文字，请先 OCR 并核对。")
        raise ValueError("没有解析到正文或表格文字，不能输出零工作量。")
    return {"source_sha256": hashlib.sha256(raw).hexdigest(), "parser_version": PARSER_VERSION,
            "blocks": blocks, "images": media, "issues": sorted(set(issues))}


def _extract_pdf(raw: bytes) -> tuple[list, list, list]:
    try:
        from pypdf import PdfReader
        from pypdf.errors import DependencyError, PyPdfError
    except ImportError as exc:
        raise ValueError("PDF 解析需要 pypdf，请用项目环境安装 requirements.txt。") from exc

    blocks, images, issues = [], [], ["pdf_table_structure_requires_review"]
    unread_pages = []
    try:
        reader = PdfReader(BytesIO(raw), strict=True)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("不处理需要密码的 PDF。")
        if len(reader.pages) > 200:
            raise ValueError("首版 PDF 不得超过200页，请按审核边界拆分。")
        for pi, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            content = page.get_contents()
            if content is None or not content.get_data().strip():
                # Blank pages still count towards page numbers in evidence references.
                issues.append(f"pdf_blank_page:{pi}")
                continue
            # pypdf's images.keys() would decode inline images via optional Pillow.
            inline = any(op == b"INLINE IMAGE" for _, op in content.operations)
            if inline or page.images.keys():
                issues.append("images_unread_requires_ocr")
                images.append({"image_id": f"PDF-P{pi:03d}", "state": "unknown", "ocr_used": False})
            if not text.strip():
                # Never silently discard a scanned page in an otherwise searchable PDF.
                unread_pages.append(str(pi))
                continue
            for li, line in enumerate(text.splitlines(), 1):
                if line.strip():
                    blocks.append({"block_id": f"P{pi:03d}.L{li:04d}", "kind": "paragraph",
                                   "text": line.strip(), "locator": {"page_number": pi, "line": li}})
    except (PyPdfError, DependencyError, LookupError, TypeError, ZlibError, NotImplementedError) as exc:
        raise ValueError("PDF 无法解析，请检查文件是否损坏、加密或编码不受支持。") from exc
    if unread_pages:
        raise ValueError(f"PDF 第 {', '.join(unread_pages)} 页有内容但无可提取文字，请先 OCR 或转换并核对。")
    return blocks, images, issues


def _extract_pure(raw: bytes) -> list:
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        raise ValueError("XML 实体/外部文档声明不属于受支持的 PURE 输入。")
    try:
        root = ET.fromstring(raw)
    except (ET.ParseError, LookupError) as exc:
        raise ValueError("PURE XML 无法解析，请检查文件格式及编码。") from exc

    def name(node):
        return node.tag.rsplit("}", 1)[-1]

    if name(root) != "req_document":
        raise ValueError("XML 首版仅支持 PURE req_document 契约。")
    blocks = []

    def append(node, body):
        text = " ".join("".join(body.itertext()).split())
        if text:
            blocks.append({"block_id": f"X{len(blocks) + 1:05d}", "kind": "paragraph", "text": text,
                           "locator": {"xml_element": name(node), "source_requirement_id": node.attrib.get("id")}})

    def walk(node):
        tag = name(node)
        if tag in ("modifier", "change_log", "file_number", "version", "issue_date", "source"):
            return
        if tag == "req":
            body = next((n for n in node if name(n) == "text_body"), None)
            if body is not None:
                append(node, body)
            return
        if tag in ("title", "text_body"):
            append(node, node)
            return
        for child in node:
            walk(child)

    walk(root)
    return blocks


def parse_document(path: Path) -> dict:
    """Extract text and report unread images. Reject unextractable non-empty PDF pages."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xls", ".xlsx", ".xlsm", ".xlsb", ".csv"}:
        raise ValueError("当前需求入口不读工作簿或 CSV，请把相关内容转为普通 DOCX 表格或 Markdown。")
    if suffix not in SUPPORTED_DOCUMENT_SUFFIXES:
        raise ValueError("仅支持 .docx/.pdf/.txt/.md/PURE.xml，旧 .doc 须受控转换。")
    if suffix == ".docx":
        return parse_docx(path)
    raw = _read_source(path)
    blocks, issues, images = [], [], []
    if suffix in (".txt", ".md"):
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("TXT/Markdown 需使用 UTF-8 编码。") from exc
        for number, line in enumerate(text.splitlines(), 1):
            if line.strip():
                blocks.append({"block_id": f"L{number:05d}", "kind": "paragraph",
                               "text": line.strip(), "locator": {"line": number}})
    elif suffix == ".xml":
        blocks = _extract_pure(raw)
        issues.append("xml_tables_and_figures_not_available")
    elif suffix == ".pdf":
        blocks, images, issues = _extract_pdf(raw)
    if not blocks:
        raise ValueError("没有可提取文本，不能输出零工作量。")
    return {"source_sha256": hashlib.sha256(raw).hexdigest(), "parser_version": PARSER_VERSION,
            "blocks": blocks, "images": images, "issues": sorted(set(issues))}
