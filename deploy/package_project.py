"""Build a portable code-only zip; excludes environments, weights and bank documents."""
from pathlib import Path
import argparse
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
ROOT_FILES={'run.py','pyproject.toml','README.md','.gitignore'}
DIRECTORIES=('src','configs','schemas','prompts','scripts','deploy','tests','docs')
EXCLUDE_DIRS={'__pycache__','.venv','.venv-autodl','.idea','.git','node_modules'}

def include(path):
    rel=path.relative_to(ROOT)
    if any(p in EXCLUDE_DIRS or p.endswith('.egg-info') for p in rel.parts):return False
    if path.name.startswith('.env') or path.name.endswith(('.pyc','.pyo','.part','.local.json')):return False
    return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='outputs/transfer/effort_project_code.zip')
    p.add_argument('--include-demo',action='store_true',help='Explicitly add the desensitized Word example, for local packaging only')
    args=p.parse_args()
    target=Path(args.output)
    if not target.is_absolute():target=ROOT/target
    files=[p for p in ROOT.iterdir() if p.is_file() and (p.name in ROOT_FILES or p.name.startswith('requirements'))]
    for directory in DIRECTORIES:
        files.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and include(p))
    files.extend(p for p in (ROOT/'data').rglob('*') if p.is_file() and p.name in ('README.md','manifest_template.csv','labels_template.csv'))
    files.extend(p for p in (ROOT/'data/system_profiles').glob('*.json') if p.name=='profiles_template.json')
    if args.include_demo:
        files.append(ROOT/'需求文档模型/银行业务需求说明书_姓名脱敏版.docx')
    target.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(target,'w',ZIP_DEFLATED) as archive:
        for file in sorted(set(files)):archive.write(file,file.relative_to(ROOT))
        # Export an empty starter rather than accidentally packaging a future internal catalog.
        archive.writestr('data/system_profiles/profiles.json','{"schema_version":"system-profile-v1","profiles":[]}\n')
        for folder in ('data/raw/','data/manifests/','data/labels/','data/processed/','data/splits/train/',
                       'data/splits/validation/','data/splits/test/','models/pretrained/','models/trained/','outputs/','logs/'):
            archive.writestr(folder,b'')
    print('Local package:',target)
    print('Files:',len(set(files)),'bytes:',target.stat().st_size)
    print('No upload performed. Venv, model weights, credentials, labels and default bank source documents excluded.')

if __name__=='__main__':main()
