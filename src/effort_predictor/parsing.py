"""OOXML parser: keep body order and cell/paragraph locations; no Word dependency."""
from __future__ import annotations

import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .common import PARSER_VERSION

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
W = "{" + NS["w"] + "}"
SUPPORTED_DOCUMENT_SUFFIXES = frozenset((".docx", ".pdf", ".txt", ".md", ".xml"))


def paragraph_text(node: ET.Element) -> str:
    parts = []
    for n in node.iter():
        if n.tag == W + "t":
            parts.append(n.text or "")
        elif n.tag in (W + "tab", W + "br", W + "cr"):
            parts.append(" " if n.tag == W + "tab" else "\n")
    return "".join(parts).strip()


def parse_docx(path: Path) -> dict:
    if path.suffix.lower() != ".docx":
        raise ValueError("首版仅接收 .docx；旧版 .doc / PDF 请先转换并核对内容。")
    raw = path.read_bytes()
    blocks, issues = [], []
    with ZipFile(path) as z:
        if sum(info.file_size for info in z.infolist()) > 100*1024*1024:
            raise ValueError('DOCX解压内容超过首版100MiB保护上限。')
        if z.getinfo('word/document.xml').file_size > 25*1024*1024:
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
        if root.find(".//w:txbxContent", NS) is not None:
            issues.append("textbox_reading_order_requires_review")
        if root.find(".//w:ins", NS) is not None or root.find(".//w:del", NS) is not None:
            issues.append("tracked_changes_requires_review")
        if any(n.startswith(("word/header", "word/footer")) and n.endswith(".xml") for n in z.namelist()):
            issues.append("headers_footers_excluded")
    if not blocks:
        raise ValueError("没有解析到正文或表格文字，不能输出零工作量。")
    return {"source_sha256": hashlib.sha256(raw).hexdigest(), "parser_version": PARSER_VERSION,
            "blocks": blocks, "images": media, "issues": sorted(set(issues))}


def parse_document(path: Path) -> dict:
    """Parse supported requirement sources without treating their contents as commands."""
    path=Path(path)
    if path.stat().st_size>25*1024*1024:raise ValueError('首版文档不得超过25MiB。')
    suffix=path.suffix.lower()
    if suffix=='.docx':return parse_docx(path)
    raw=path.read_bytes()
    blocks=[];issues=[];images=[]
    if suffix in ('.txt','.md'):
        text=raw.decode('utf-8-sig')
        for number,line in enumerate(text.splitlines(),1):
            if line.strip():blocks.append({'block_id':f'L{number:05d}','kind':'paragraph','text':line.strip(),'locator':{'line':number}})
    elif suffix=='.xml':
        if b'<!DOCTYPE' in raw.upper() or b'<!ENTITY' in raw.upper():raise ValueError('XML实体/外部文档声明不属于受支持的PURE输入。')
        root=ET.fromstring(raw)
        def name(node):return node.tag.rsplit('}',1)[-1]
        if name(root)!='req_document':raise ValueError('XML首版仅支持PURE req_document契约。')
        def append(node,text):
            if text.strip():
                blocks.append({'block_id':f'X{len(blocks)+1:05d}','kind':'paragraph','text':text.strip(),
                               'locator':{'xml_element':name(node),'source_requirement_id':node.attrib.get('id')}})
        def walk(node):
            tag=name(node)
            if tag in ('modifier','change_log','file_number','version','issue_date','source'):return
            if tag=='req':
                body=next((n for n in node if name(n)=='text_body'),None)
                if body is not None:append(node,' '.join(''.join(body.itertext()).split()))
                return
            if tag in ('title','text_body'):
                append(node,' '.join(''.join(node.itertext()).split()));return
            for child in node:walk(child)
        walk(root)
        issues.append('xml_tables_and_figures_not_available')
    elif suffix=='.pdf':
        try:from pypdf import PdfReader
        except ImportError as e:raise ValueError('PDF解析需要pypdf，请用项目环境安装requirements.txt。') from e
        reader=PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(''):raise ValueError('不处理需要密码的PDF。')
        if len(reader.pages)>200:raise ValueError('首版PDF不得超过200页，请按审核边界拆分。')
        for pi,page in enumerate(reader.pages,1):
            text=page.extract_text() or ''
            if not text.strip():issues.append('pdf_page_without_text_requires_ocr')
            for li,line in enumerate(text.splitlines(),1):
                if line.strip():blocks.append({'block_id':f'P{pi:03d}.L{li:04d}','kind':'paragraph','text':line.strip(),'locator':{'page_number':pi,'line':li}})
            # Inspect identifiers only; do not decode images or require Pillow for text parsing.
            if page.images.keys():
                issues.append('images_unread_requires_ocr')
                images.append({'image_id':f'PDF-P{pi:03d}','state':'unknown','ocr_used':False})
        issues.append('pdf_table_structure_requires_review')
    else:raise ValueError('仅支持.docx/.pdf/.txt/.md/PURE.xml；旧.doc须受控转换。')
    if not blocks:raise ValueError('没有可提取文本，不能输出零工作量。')
    return {'source_sha256':hashlib.sha256(raw).hexdigest(),'parser_version':'source-parser-v2',
            'blocks':blocks,'images':images,'issues':sorted(set(issues))}
