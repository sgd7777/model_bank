"""Copy the local redacted Word files and their explicit person-day labels once.

Run from the private checkout. This does not change source files, review status,
partitions or labels. Re-running compares all existing files before adding any.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DAY_FIELDS = ("development_days", "testing_days")


def _days(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise ValueError("人天必须是明确的数值")
    days = Decimal(value)
    if not days.is_finite() or days < 0:
        raise ValueError("人天必须是非负有限数值")
    return days


def _labels(folder: Path, request_id: str) -> list[Decimal]:
    label = json.loads((folder / "工作量标签.json").read_text(encoding="utf-8-sig"), parse_float=Decimal)
    if not isinstance(label, dict) or label.get("requirement_id") != request_id:
        raise ValueError("标签编号与目录不一致")
    if label.get("unit", "人天") != "人天":
        raise ValueError("标签单位不明确")
    tasks = label.get("tasks")
    if tasks is not None and (not isinstance(tasks, list) or any(not isinstance(t, dict) for t in tasks)):
        raise ValueError("工作量明细格式不明确")
    days = []
    for field in DAY_FIELDS:
        total = _days(label.get(field))
        # Null rows are left unassigned. Only the explicit top-level label is exported.
        parts = [_days(t[field]) for t in tasks or [] if t.get(field) is not None]
        if parts and sum(parts) != total:
            raise ValueError(f"{field} 明细与原始汇总冲突")
        days.append(total)
    return days


def _plan(source: Path) -> dict[Path, bytes]:
    files = {}
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("request_id", *DAY_FIELDS))
    for folder in sorted(source.glob("REQ-*")):
        if not folder.is_dir():
            continue
        match = re.match(r"^(REQ-[0-9]+)(?:[_-]|$)", folder.name)
        if not match:
            raise ValueError("发现无法识别编号的需求目录")
        request_id = match[1]
        target = Path("data/documents") / f"{request_id}.docx"
        if target in files:
            raise ValueError(f"{request_id} 目录重复")
        try:
            blob = (folder / "需求说明书.docx").read_bytes()
            with ZipFile(io.BytesIO(blob)) as archive:
                if "word/document.xml" not in archive.namelist() or archive.testzip() is not None:
                    raise ValueError("Word 文件不完整")
            writer.writerow((request_id, *_labels(folder, request_id)))
        except (OSError, BadZipFile) as exc:
            raise ValueError(f"{request_id} 缺少可读的说明书或标签") from exc
        except ValueError as exc:
            raise ValueError(f"{request_id} {exc}") from exc
        files[target] = blob
    if not files:
        raise ValueError("未找到原始需求目录")
    files[Path("data/labels.csv")] = buffer.getvalue().encode("utf-8")
    return files


def _check_destinations(root: Path, files: dict[Path, bytes]) -> list[Path]:
    if (root / ".git").exists():
        names = {p.as_posix().encode("utf-8") for p in files}
        result = subprocess.run(["git", "check-ignore", "-z", "--stdin"], cwd=root,
                                input=b"\0".join(sorted(names)) + b"\0", capture_output=True)
        if result.returncode or set(result.stdout.rstrip(b"\0").split(b"\0")) != names:
            raise ValueError("存在未受 Git 忽略规则保护的目标文件")
    documents = root / "data/documents"
    if documents.exists() and any(p.name != ".gitkeep" and p.relative_to(root) not in files
                                  for p in documents.iterdir()):
        raise ValueError("文档目录已有其他文件，未执行合并或覆盖")
    missing = []
    for rel, blob in files.items():
        target = root / rel
        if target.resolve() != target or target.is_symlink():
            raise ValueError("目标路径含链接，已停止")
        if not target.exists():
            missing.append(rel)
        elif not target.is_file() or target.read_bytes() != blob:
            raise ValueError(f"{rel.name} 与来源不一致，未覆盖")
    return missing


def prepare(root: Path = ROOT, *, check: bool = False) -> dict:
    root = root.resolve()
    files = _plan(root / "训练文档")
    missing = _check_destinations(root, files)
    if check and missing:
        raise ValueError(f"尚缺 {len(missing)} 个目标文件")
    for rel in missing:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(files[rel])
        if path.read_bytes() != files[rel]:
            raise ValueError(f"{rel.name} 写入后比对失败")
    return {"documents": len(files) - 1, "labels": len(files) - 1, "created_files": len(missing)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="复制脱敏需求文档和原有人天标签")
    parser.add_argument("--check", action="store_true", help="仅比对来源与目标，不写入")
    try:
        print(json.dumps(prepare(check=parser.parse_args().check)))
    except ValueError as error:
        sys.exit(str(error))
    except OSError:
        sys.exit("无法读取或创建本地文件，请检查目录权限和 Git 环境。")
