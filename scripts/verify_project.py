"""Reproduce local engineering checks; never trains a real LLM or fabricates samples."""
from datetime import datetime,timezone
from importlib import metadata
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
VERIFICATION="pipeline/outputs/verification"
ENVIRONMENT="deploy/outputs"


def run(arguments,expected=0,log=None):
    completed=subprocess.run([sys.executable,'-X','utf8',*arguments],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    output=completed.stdout+completed.stderr
    if log:
        path=ROOT/log;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(output,encoding='utf-8')
    return {'status':'passed' if completed.returncode==expected else 'failed','exit_code':completed.returncode,
            'expected_exit_code':expected,'log':log},output


if __name__=='__main__':
    checks={}
    checks['pip_check'],_=run(['-m','pip','check'],log=f'{ENVIRONMENT}/pip_check_v03.txt')
    checks['tests'],output=run(['-m','unittest','discover','-s','tests','-v'],log=f'{VERIFICATION}/test_results_v03_final.txt')
    count=re.search(r'Ran (\d+) tests?',output)
    checks['tests']['count']=int(count.group(1)) if count else None
    checks['doctor'],_=run(['run.py','doctor','--check-imports','--output',f'{ENVIRONMENT}/environment_v03.json'])
    environment=json.loads((ROOT/f'{ENVIRONMENT}/environment_v03.json').read_text(encoding='utf-8'))
    if environment.get('classification_ready') is not True:checks['doctor']['status']='failed'
    sample=ROOT/'pipeline/data/reference/银行业务需求说明书_姓名脱敏版.docx'
    if sample.is_file():checks['actual_document_demo'],_=run(['run.py','demo','--output','pipeline/outputs/demo'])
    else:checks['actual_document_demo']={'status':'not_run','reason':'Private example excluded from code-only package'}
    checks['lora_missing_data_guard'],_=run(['llm/scripts/train_lora.py','--config','configs/lora_qlora.json','--dry-run'],expected=2,log='llm/outputs/lora/dry_run_v03.txt')
    checks['lora_missing_data_guard']['notice']='Expected refusal for the current empty reviewed SFT set; not a training success.'
    packages={}
    for name in ('jsonschema','numpy','scipy','scikit-learn','joblib','threadpoolctl','catboost','pandas','pypdf','six','python-dateutil','pytz','tzdata','matplotlib','plotly','graphviz'):
        try:packages[name]=metadata.version(name)
        except metadata.PackageNotFoundError:packages[name]=None
    result={'created_at':datetime.now(timezone.utc).isoformat(),'status':'passed' if all(c['status'] in ('passed','not_run') for c in checks.values()) else 'failed',
            'python_executable':sys.executable,'packages':packages,'checks':checks,
            'business_accuracy_measured':False,'real_8b_generation_verified':False,'gpu_lora_run':False,'remote_autodl_run':False,
            'notice':'Only engineering behavior was checked. Real weights, verified training labels and an independent business test set are still required.'}
    path=ROOT/f'{VERIFICATION}/verification_v03.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    old=ROOT/f'{ENVIRONMENT}/dependency_repair_report.json'
    report=json.loads(old.read_text(encoding='utf-8')) if old.exists() else {}
    if 'existing_tests' in report:report['historical_existing_tests']=report.pop('existing_tests')
    report.update(status='classification_ready',packages=packages,executable=sys.executable,
                  final_checks=result['checks'],final_verification_file=f'{VERIFICATION}/verification_v03.json',global_python_modified=False)
    old.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if result['status']=='passed' else 2)
