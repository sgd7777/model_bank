"""Import public source material as unreviewed candidates, never fabricate role labels."""
from __future__ import annotations
import csv
import hashlib
from pathlib import Path
from .common import ROOT,write_json,write_jsonl
from .parsing import parse_document
from .sanitization import sanitize_document


def import_pure(directory,output):
    directory=Path(directory);output=Path(output)
    documents=sorted(p for p in directory.rglob('*.xml') if '__MACOSX' not in p.parts and not p.name.startswith('._'))
    rows=[];errors=[];annotations=[];labels=[]
    for index,path in enumerate(documents,1):
        identifier=f'PUBLIC-PURE-{index:03d}'
        try:
            parsed,audit=sanitize_document(parse_document(path))
        except (ValueError,OSError) as e:
            errors.append({'source':str(path),'error':str(e)});continue
        dest=output/'parsed'/f'{identifier}.json';write_json(dest,parsed)
        rows.append({'requirement_id':identifier,'family_id':identifier,'system_id':'unknown','document_path':str(path.resolve()),
                     'document_version':'PURE-v2','estimation_as_of':'','extraction_quality':'pending',
                     'source_ref':'https://zenodo.org/records/7118517','source_sha256':parsed['source_sha256'],
                     'license':'Record CC-BY-4.0; underlying-document rights need review',
                     'license_review_status':'pending','source_verified':True,'review_status':'pending','source_kind':'public_original',
                     'parsed_block_count':len(parsed['blocks'])})
        annotations.append({'requirement_id':identifier,'family_id':identifier,'split':'unassigned','review_status':'pending',
                            'document_path':str(path.resolve()),'target_path':str((output/'reviewed'/f'{identifier}.json').resolve()),
                            'source_verified':True,'source_kind':'public','source_ref':'https://zenodo.org/records/7118517',
                            'license':'cc-by-4.0(record); review original document rights','license_review_status':'pending',
                            'source':{'kind':'public','reference':'https://zenodo.org/records/7118517',
                                      'license':'cc-by-4.0(record); review original document rights',
                                      'license_review_status':'pending'},'annotation_scope':'full_document'})
        labels.append({'requirement_id':identifier,'label_kind':'unknown','scope_version':'SCOPE_PENDING','label_quality':'pending',
                       'development_hours':'','testing_hours':'','label_recorded_at':'','label_confirmed_at':'',
                       'label_source':'not_provided_by_public_dataset','source_locator':''})
    output.mkdir(parents=True,exist_ok=True)
    write_jsonl(output/'sources.jsonl',rows);write_jsonl(output/'annotation_index.jsonl',annotations)
    for filename,values in (('manifest.csv',rows),('labels_to_review.csv',labels)):
        if values:
            fields=list(values[0])
            with (output/filename).open('w',encoding='utf-8-sig',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(values)
    summary={'source':'PURE','imported_documents':len(rows),'parse_errors':errors,'dual_role_labeled_documents':0,
             'verified_training_documents':0,'status':'candidates_require_manual_annotation_and_rights_review',
             'notice':'缺失开发/测试标签留空，不用故事点、总项目工时或LLM估计拆分补造。'}
    write_json(output/'import_report.json',summary)
    return summary


def audit_dual_role_labels(manifest,labels):
    from .dataset import load_manifest
    rows=load_manifest(Path(manifest),Path(labels));eligible=[];issues=[]
    for row in rows:
        reasons=[]
        if row['label_kind'] not in ('estimated','actual'):reasons.append('unknown_label_kind')
        if row['label_quality']!='verified':reasons.append('unreviewed_effort_labels')
        if row['extraction_quality']!='verified':reasons.append('unreviewed_extraction')
        if row['development_hours'] is None:reasons.append('missing_development_hours')
        if row['testing_hours'] is None:reasons.append('missing_testing_hours')
        if not row['estimation_as_of'] or not row['label_confirmed_at']:reasons.append('missing_time_provenance')
        if not row['scope_version'] or row['scope_version']=='SCOPE_PENDING':reasons.append('unconfirmed_activity_scope')
        if reasons:issues.append({'requirement_id':row['requirement_id'],'reasons':reasons})
        else:eligible.append(row['requirement_id'])
    return {'documents':len(rows),'fully_labeled_reviewed_documents':len(eligible),'eligible_ids':eligible,'issues':issues,
            'notice':'这是入库审计，不是模型准确率；单角色缺失样本仍可另用于对应角色，但不能宣称双标签齐备。'}
