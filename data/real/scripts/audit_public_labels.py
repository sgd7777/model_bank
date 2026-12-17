import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from effort_predictor.common import ROOT,write_json
from effort_predictor.public_data import audit_dual_role_labels

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',default='data/real/data/public_candidates/manifest.csv')
    parser.add_argument('--labels',default='data/real/data/public_candidates/labels_to_review.csv')
    parser.add_argument('--output',default='data/real/outputs/label_audits/public_labels.json')
    args=parser.parse_args()
    def path(value):
        p=Path(value);return p if p.is_absolute() else ROOT/p
    result=audit_dual_role_labels(path(args.manifest),path(args.labels))
    write_json(path(args.output),result)
    print(f"文档{result['documents']}份；双标签及审核齐备{result['fully_labeled_reviewed_documents']}份。详情：{args.output}")
