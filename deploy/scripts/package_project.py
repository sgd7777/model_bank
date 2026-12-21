"""Create a code-only transfer ZIP for AutoDL and internal deployment."""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
CODE = ("src", "configs", "schemas", "prompts", "scripts", "tests", ".run",
        "llm/scripts", "deploy/scripts", "classifier/scripts", "pipeline/scripts", "data/real/scripts")
EXTENSIONS = {".py", ".ps1", ".sh", ".txt", ".json", ".xml"}
FILES = ("run.py", "pyproject.toml", "README.md", ".gitignore",
         "deploy/README.md", "deploy/runtime.md", "llm/README.md", "classifier/README.md", "docs/research-status.md",
         "docs/experiment-guide.md", "data/effort-labels.template.csv", "data/partitions.template.csv",
         "docs/model-method.md", "docs/figures/system-architecture.svg", "docs/figures/model-architecture.svg",
         "data/README.md", "data/manifests/manifest_template.csv", "data/labels/labels_template.csv",
         "data/system_profiles/profiles.json", "data/system_profiles/profiles_template.json")


def source_files(directory):
    for path in directory.rglob("*"):
        relative = path.relative_to(directory)
        if (path.is_file() and not path.is_symlink() and path.suffix in EXTENSIONS
                and not any(part.startswith(".") or part == "__pycache__" for part in relative.parts)
                and ".local." not in path.name):
            yield path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "deploy/outputs/transfer/model_bank_project.zip")
    args = parser.parse_args()
    files = {ROOT / name for name in FILES}
    files.update(ROOT.glob("requirements*.txt"))
    for directory in CODE:
        files.update(source_files(ROOT / directory))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".zip.tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT))
    temp.replace(args.output)
    print(f"{args.output} ({len(files)} files)")


if __name__ == "__main__":
    main()
