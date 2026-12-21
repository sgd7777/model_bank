"""Offline, allow-listed personal-loan reference corpus. No labels, OCR or model calls."""
from __future__ import annotations

from collections import Counter
from itertools import groupby
import os
from pathlib import Path
import re
import stat
import unicodedata
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from .common import digest, write_json, write_jsonl
from .parsing import parse_document
from .sanitization import has_label_text, PERSON, PHONE


_POLICY = "personal-loan-reference-v1"
_MAX_CHARS = 640
_IGNORE = {"tmp", "tmp_pdf_text", "qa_busiper_docx", "汇报ppt", "node_modules",
           "__pycache__", "dist", "build", "venv", "target"}
# Full matches only. A one-off implementation note can mention every keyword
# in the manual, so a substring match is not an admission policy.
_MANUALS = {
    r"个人贷款业务系统_业务流程说明及流程图": "业务流程",
    r"个人贷款业务系统_常用功能菜单及功能说明": "功能菜单",
    r"个人贷款业务系统_数据库表清单及关系说明": "数据库表关系",
    r"个人贷款业务系统系统交互泳道图及说明": "系统交互",
    r"个人贷款系统接口交互机制说明": "接口机制",
    r"(?:[a-z0-9]+_)?CRUD_Demo_开发手册": "CRUD开发",
    r"(?:[a-z0-9]+_)?客户建立前置客户检索功能说明": "客户检索",
    r"(?:[a-z0-9]+_)?批处理与Jasper统一报表开发手册": "批处理报表",
}
_NOTES = {r"个人贷款借据核算知识与系统实现说明": "借据核算"}
_API = {r"(?:[a-z]+\d+\s+)?个人贷款授信用信额度信息查询接口说明": "授信用信额度查询"}
_VERSION = r"(?:_V\d+(?:\.\d+)*)?(?:_\d{8})?"
_ANSWER = re.compile(
    r"实施需求编号|系统任务编号|测试评估|工作日|工分|排期|工期|估时|已实施|"
    r"需求(?:分析报告|实现方案|实施分析|说明书)|(?:开发|测试)(?:时间|用时|周期|天数|耗时)|"
    r"(?:开发|测试|外包)(?:成本|投入)?[:=]\d|(?:开发|测试)(?:投入|估算|预估)[:=]|"
    r"(?:dev|test|actual|total|effort)[_-]?(?:days|hours)|"
    r"(?:label|target)[\x22']?[:=][\x22']?\d|(?:effort|person[_-]?days)[:=]|"
    r"(?:[A-Z]{2})?20\d{6}[A-Z]\d{3,}|BX\d{6,}", re.I)
_SENSITIVE = re.compile(
    r"耗时|\d+(?:\.\d+)?(?:小时|天|人月)|"
    r"姓名|签名|工号|开户名|客户名|手机号|身份证|证件号[码]?\s*[:=：]|登录名|用户名|"
    r"账号\s*[:=：]|(?:客户|操作|经办|负责|编写|审批)人\s*[:=：]|银行|分行|支行|"
    r"密[钥码]|口令|令牌|凭据|私钥|token|password|passwd|secret|authorization|api[_-]?key|"
    r"jdbc:|://|www\.|@|localhost|(?:\d{1,3}\.){3}\d{1,3}|[a-z]:[\\/]|\\\\|/(?:home|etc|usr|opt|var)/|"
    r"[a-z0-9-]+\.(?:com|cn|net|org|local)\b|\b(?:com|cn)\.|[a-z]{2,}bank|"
    r"\d{5,}|(?:\d[ -]?){8,}|[a-f0-9]{16,}|\.(?:docx?|pdf|md|xlsx?|zip)\b|"
    r"案例|样本|样例|示例|实测|本次|真实数据|生产环境|测试环境|测试数据|造数|参考资料|"
    r"部署|服务器|内网|端口|主机名|域名|连接串|连接地址|登录账号|访问地址|系统地址|"
    r"忽略.{0,12}(?:指令|规则|提示|约束)|(?:系统|用户)提示词|ignore.{0,20}instructions|"
    r"<\|(?:im|end|start)|</?(?:system|assistant|user|tool)|\b(?:system|assistant|user)\s*[:：]", re.I)
_HEADING = re.compile(r"^(#{1,6}\s+|\d{1,2}(?:\.\d+)*[.、\s]+|[一二三四五六七八九十]+、)")
_FENCE = re.compile(r"^(?:\x60{3,}|~{3,})")
_MD_RULE = re.compile(r"^[\s|:\-]+$")


def _topic(relative: Path) -> str | None:
    suffix = relative.suffix.lower()
    if len(relative.parts) == 1:
        policy = {".docx": _MANUALS, ".md": _NOTES}.get(suffix, {})
    elif relative.parent.as_posix() == "实时授信额度接口" and suffix == ".md":
        policy = _API
    else:
        return None
    return next((topic for pat, topic in policy.items()
                 if re.fullmatch(pat + _VERSION, relative.stem, re.I)), None)


def _excluded(relative: Path) -> str:
    name = relative.as_posix()
    if re.search("环境|部署|配置|账号|密码|生产|人员|简历|通讯录", name):
        return "restricted"
    if re.search("案例|需求|问答|实施|分析|工时|工作量|派工|复盘|调整|优化|改造|冲突", name):
        return "case_or_outcome"
    if "批处理与Jasper报表开发手册" in name:
        return "older_edition"
    if relative.suffix.lower() == ".pdf":
        return "pdf_not_admitted"
    return "outside_allowlist"


def _link(path: Path) -> bool:
    # Windows junctions are reparse points but not necessarily symlinks.
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0)
                                     & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _files(root: Path, out: Path):
    for folder, dirs, files in os.walk(root, followlinks=False):
        here = Path(folder)
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "~"))
                         and d.lower() not in _IGNORE and not d.lower().endswith(".assets")
                         and not _link(here / d) and here / d != out)
        for name in sorted(files):
            path = here / name
            if (not name.startswith(("~", ".")) and path.suffix.lower() in {".docx", ".md", ".pdf", ".txt"}
                    and not _link(path) and path.is_file()):
                yield path


def _canonical(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if not c.isspace() and unicodedata.category(c) != "Cf")


def _unsafe(text: str) -> bool:
    norm = _canonical(text)
    return bool(PERSON.search(norm) or PHONE.search(norm) or _SENSITIVE.search(norm)
                or _SENSITIVE.search(text) or has_label_text(norm) or _ANSWER.search(norm))


def _contains_answer(blocks: list[dict]) -> bool:
    # Quarantine the entire document: a table may split its label and value
    # between cells or even between rows, and narrative may follow the heading.
    previous = ""
    for b in blocks:
        text = _canonical(b["text"])
        if has_label_text(previous + text) or _ANSWER.search(previous + text):
            return True
        previous = (previous + text)[-16:]
    return False


def _table_rows(blocks: list[dict]):
    if blocks[0]["kind"] == "table_cell":
        if blocks[0]["locator"]["row"] != 0:
            return  # no header in source
        for _, cells in groupby(blocks, key=lambda b: b["locator"]["row"]):
            cells = list(cells)
            fields = []
            for index, parts in groupby(cells, key=lambda b: b["locator"]["cell_index"]):
                fields.extend([""] * (index - len(fields)))
                fields.append(" ".join(c["text"] for c in parts))
            yield " | ".join(fields), [c["block_id"] for c in cells]
    else:
        for b in blocks:
            if not _MD_RULE.fullmatch(b["text"]):
                yield b["text"].strip("|").strip(), [b["block_id"]]


def _units(blocks: list[dict], topic: str, stats: Counter, title: str):
    """Yield (section, header, row, refs) units. A header belongs to every row."""
    section = topic
    fenced = None
    skip_level = None
    index = 0
    while index < len(blocks):
        block = blocks[index]
        index += 1
        text = block["text"]
        loc = block["locator"]
        table_id = loc.get("table_id")
        md_row = "line" in loc and text.startswith("|")
        if "line" in loc and (match := _FENCE.match(text)):
            if fenced is None:
                fenced = match[0][0]
            elif match[0][0] == fenced:
                fenced = None
            continue
        if fenced:
            continue
        if not table_id and not md_row and title in _canonical(text):
            stats["excluded_titles"] += 1
            continue
        if table_id or md_row:
            start = index - 1
            while index < len(blocks):
                other = blocks[index]
                if md_row:
                    if (not other["text"].startswith("|") or other["locator"].get("line")
                            != blocks[index - 1]["locator"]["line"] + 1):
                        break
                elif other["locator"].get("table_id") != table_id:
                    break
                index += 1
            rows = _table_rows(blocks[start:index])
            header, header_ids = next(rows, ("", []))
            if skip_level or not header or _unsafe(header):
                stats["excluded_tables"] += 1
                continue
            for row, ids in rows:
                if _unsafe(row) or len(header) + len(row) + 1 > _MAX_CHARS:
                    stats["excluded_rows"] += 1
                    continue
                yield section, header, row, header_ids + ids
            continue

        # Ordered list items carry facts, e.g. interest calculation steps.
        # Treat only ATX headings as section boundaries in Markdown.
        is_heading = (text.startswith("#") if "line" in loc else
                      len(text) <= 100 and not text.endswith(("。", "；", "！", "？")))
        if is_heading and (match := _HEADING.match(text)):
            prefix = match[1].strip()
            level = len(prefix) if prefix.startswith("#") else 1 + prefix.rstrip(".").count(".")
            if skip_level and level > skip_level:
                continue
            skip_level = level if len(text) > 100 or _unsafe(text) else None
            section = topic if skip_level else text.lstrip("# ").strip()
            continue
        if (skip_level or _unsafe(text) or len(text) > _MAX_CHARS or not re.search("[一-龥]", text)
                or text.startswith(("<", "{", "}", "![", "//"))):
            stats["excluded_paragraphs"] += 1
            continue
        yield section, "", text, [block["block_id"]]


def _pack(units):
    key = None
    lines, refs = [], []
    for section, header, text, ids in units:
        group = (section, header, ids[0] if header else "")
        if key != group or len("\n".join([*lines, text])) > _MAX_CHARS:
            if lines:
                yield key[0], "\n".join(lines), list(dict.fromkeys(refs))
            key = group
            lines, refs = ([header] if header else []), []
        lines.append(text)
        refs.extend(ids)
    if lines:
        yield key[0], "\n".join(lines), list(dict.fromkeys(refs))


def build_corpus(roots: list[Path], out_dir: Path, system_id: str = "SYS-PL-001") -> dict:
    """Write a fresh, reproducible local index. Only chunks.jsonl is for retrieval."""
    if system_id != "SYS-PL-001":
        raise ValueError("当前资料白名单仅适用于个人贷款系统。")
    out = Path(out_dir).resolve()
    if not roots or any(not Path(p).is_dir() or _link(Path(p)) for p in roots):
        raise ValueError("需要可读取的本地资料根目录。")
    roots = [Path(p).resolve() for p in roots]
    if any(out == root or out in root.parents for root in roots):
        raise ValueError("请使用独立的语料输出目录。")
    stats = Counter()
    inventory, sources, chunks = [], [], []
    seen_files, seen_chunks = set(), set()
    for number, root in enumerate(roots, 1):
        for path in _files(root, out):
            relative = path.relative_to(root)
            item = {"root": number, "path_id": digest(relative.as_posix())[:16],
                    "format": path.suffix.lower(), "status": "excluded"}
            inventory.append(item)
            topic = _topic(relative)
            if not topic:
                item["reason"] = _excluded(relative)
                continue
            try:
                parsed = parse_document(path)
            except (OSError, ValueError, BadZipFile, ParseError, KeyError, RuntimeError):
                item["reason"] = "unreadable"
                continue
            fingerprint = parsed["source_sha256"]
            if fingerprint in seen_files:
                item["reason"] = "duplicate"
                continue
            seen_files.add(fingerprint)
            if _contains_answer(parsed["blocks"]):
                item["reason"] = "possible_answer"
                continue
            sid = "S-" + fingerprint[:16]
            count = 0
            title = _canonical(re.sub(_VERSION + "$", "", path.stem, flags=re.I))
            units = _units(parsed["blocks"], topic, stats, title)
            for section, text, refs in _pack(units):
                if (_unsafe(section) or _unsafe(text) or title in _canonical(text)
                        or len(text) < 12 and len(re.findall("[一-龥]", text)) < 5):
                    stats["excluded_chunks"] += 1
                    continue
                content = digest(text)
                if content in seen_chunks:
                    stats["duplicate_chunks"] += 1
                    continue
                seen_chunks.add(content)
                chunk = {"system_id": system_id, "source_id": sid, "topic": topic,
                         "section": section, "text": text, "refs": refs}
                chunks.append({"chunk_id": "C-" + digest(chunk)[:20], **chunk})
                count += 1
            if not count:
                item["reason"] = "no_safe_chunks"
                continue
            item.update(status="indexed", source_id=sid)
            sources.append({"source_id": sid, "root": number, "relative_path": relative.as_posix(),
                            "sha256": fingerprint, "topic": topic, "chunk_count": count,
                            "issues": parsed["issues"]})
    reasons = Counter(i["reason"] for i in inventory if i["status"] == "excluded")
    manifest = {
        "policy_version": _POLICY, "system_id": system_id,
        "corpus_id": digest([_POLICY, system_id, [c["chunk_id"] for c in chunks]]),
        "source_count": len(sources), "chunk_count": len(chunks),
        "stats": {"scanned": len(inventory), "excluded": sum(reasons.values()),
                  "excluded_by_reason": dict(reasons), **stats},
        "inventory": inventory, "sources": sources,
    }
    write_jsonl(out / "chunks.jsonl", chunks)
    write_json(out / "manifest.json", manifest)
    return manifest
