"""Package code, instructions, empty templates and synthetic quickstart files."""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
SECTIONS = (
    "data/simulation", "data/real", "llm", "classifier",
    "pipeline", "deploy",
)
CORE = ("src", "configs", "schemas", "prompts", "scripts", "tests")
SOURCE_SUFFIXES = frozenset((".py", ".ps1", ".sh", ".txt", ".json", ".md", ".png", ".svg", ".mmd"))
ROOT_FILES = ("run.py", "pyproject.toml", "README.md", ".gitignore")
TEMPLATES = (
    "data/README.md", "data/manifests/manifest_template.csv", "data/labels/labels_template.csv",
    "data/labels/worklog_scope_template.csv", "data/labels/worklogs_template.csv",
    "data/system_profiles/profiles_template.json",
    "pipeline/examples/sample_a.md", "pipeline/examples/sample_b.txt",
)
DEMO = "pipeline/data/reference/银行业务需求说明书_姓名脱敏版.docx"


def source_files(directory):
    for path in directory.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(directory).parts):
            continue
        if path.suffix in SOURCE_SUFFIXES and not path.name.endswith(".local.json"):
            yield path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="deploy/outputs/transfer/model_bank_project.zip")
    parser.add_argument("--include-demo", action="store_true", help="Add the locally approved bank reference document")
    args = parser.parse_args()
    target = ROOT / args.output
    files = {ROOT / name for name in (*ROOT_FILES, *TEMPLATES)}
    files.update(ROOT.glob("requirements*.txt"))
    for directory in CORE:
        files.update(source_files(ROOT / directory))
    for section in SECTIONS:
        folder = ROOT / section
        files.add(folder / "README.md")
        if (folder / ".gitignore").is_file():
            files.add(folder / ".gitignore")
        for group in ("docs", "scripts", "configs"):
            files.update(source_files(folder / group))
    if args.include_demo:
        files.add(ROOT / DEMO)

    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT))
        archive.writestr("data/system_profiles/profiles.json", '{"schema_version":"system-profile-v1","profiles":[]}\n')
        for folder in (
            "data/raw", "data/manifests", "data/labels", "data/real/data/public_sources",
            "data/real/data/public_candidates", "llm/data/extraction_annotations", "llm/models/pretrained",
            "llm/models/adapters", "classifier/outputs/models", "pipeline/data/processed",
            "pipeline/data/splits", "logs", *(f"{section}/outputs" for section in SECTIONS),
        ):
            archive.writestr(folder + "/", b"")
    print(f"本地代码包已生成。{target}")
    print(f"{len(files)} 个文件，{target.stat().st_size} 字节。")


if __name__ == "__main__":
    main()
