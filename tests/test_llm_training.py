"""SFT fixtures are synthetic and temporary; no model performance is claimed."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from effort_predictor.common import load_config,write_json,write_jsonl
from effort_predictor.pipeline import analyze_document
from effort_predictor.llm_training import (OWNED,audit_partitions,encode_completion,export_annotations,
    human_provenance,load_sft_partitions,pad_completion_batch,prepare_annotation,run_lora_training)
from effort_predictor.llm_evaluation import evaluate_saved_predictions


class FakeTokenizer:
    eos_token_id=2
    def apply_chat_template(self,*args,**kwargs):return 'PROMPT>'
    def __call__(self,text,**kwargs):return {'input_ids':[ord(c)+10 for c in text]}


class LLMTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name);self.cfg=load_config()
    def tearDown(self):self.temp.cleanup()

    def annotation(self,id_,split,family=None,body=None):
        doc=self.folder/(id_+'.docx')
        text=body or '仅测试合成需求：增加访客预约字段'+id_
        xml='<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>'+escape(text)+'</w:t></w:r></w:p></w:body></w:document>'
        with ZipFile(doc,'w') as z:z.writestr('word/document.xml',xml)
        analysis=analyze_document(doc,id_,'unknown',self.cfg)
        target=self.folder/(id_+'.target.json');write_json(target,analysis['requirement'])
        return {'requirement_id':id_,'family_id':family or id_,'split':split,'review_status':'verified',
                'source_verified':True,'source':{'kind':'internal_authorized','reference':'synthetic-test-fixture-only'},
                'document_path':str(doc),'target_path':str(target)}

    def partitions(self):
        return {part:[prepare_annotation(self.annotation(part,part),self.cfg)] for part in ('train','validation','test')}

    def test_unreviewed_target_rejected(self):
        row=self.annotation('a','train');row['review_status']='generated'
        with self.assertRaisesRegex(ValueError,'人工审核'):prepare_annotation(row,self.cfg)

    def test_unverified_source_rejected(self):
        row=self.annotation('a','train');row['source_verified']=False
        with self.assertRaisesRegex(ValueError,'来源须核验'):prepare_annotation(row,self.cfg)

    def test_public_source_requires_verified_permission(self):
        row=self.annotation('a','train');row['source']={'kind':'public','reference':'https://example.invalid/synthetic-fixture'}
        with self.assertRaisesRegex(ValueError,'许可'):prepare_annotation(row,self.cfg)

    def test_family_leakage_rejected(self):
        values=self.partitions();values['test'][0]['family_id']=values['train'][0]['family_id']
        report=audit_partitions(values,self.cfg)
        self.assertEqual(report['status'],'blocked');self.assertTrue(any('family_id' in e for e in report['errors']))

    def test_document_fingerprint_leakage_rejected_for_different_chunks(self):
        values=self.partitions();values['test'][0]['document_content_fingerprint']=values['train'][0]['document_content_fingerprint']
        report=audit_partitions(values,self.cfg)
        self.assertTrue(any('document_content_fingerprint' in e for e in report['errors']))

    def test_effort_target_cannot_be_inserted(self):
        row=prepare_annotation(self.annotation('a','train'),self.cfg)
        target=json.loads(row['completion']);target['development_hours']=24;row['completion']=json.dumps(target)
        report=audit_partitions({'train':[row]},self.cfg)
        self.assertTrue(any('总工时' in e for e in report['errors']))

    def test_numeric_effort_hidden_in_unknowns_is_rejected(self):
        row=prepare_annotation(self.annotation('a','train'),self.cfg)
        target=json.loads(row['completion']);target['unknowns'].append('开发3人天')
        row['completion']=json.dumps(target)
        report=audit_partitions({'train':[row]},self.cfg)
        self.assertTrue(any('数值工时' in e for e in report['errors']))

    def test_mask_supervises_only_completion_and_eos(self):
        row={'requirement_id':'a','prompt_messages':[],'completion':'{"ok":true}'}
        encoded=encode_completion(FakeTokenizer(),row,100)
        self.assertEqual(encoded['labels'][:7],[-100]*7)
        self.assertEqual(encoded['labels'][7:],encoded['input_ids'][7:])
        self.assertEqual(encoded['labels'][-1],2)

    def test_long_input_is_not_silently_truncated(self):
        row={'requirement_id':'a','prompt_messages':[],'completion':'{"ok":true}'}
        with self.assertRaisesRegex(ValueError,'拒绝截断'):encode_completion(FakeTokenizer(),row,10)

    def test_padding_is_not_part_of_loss(self):
        one=encode_completion(FakeTokenizer(),{'requirement_id':'a','prompt_messages':[],'completion':'{}'},100)
        two=encode_completion(FakeTokenizer(),{'requirement_id':'b','prompt_messages':[],'completion':'{"x":1}'},100)
        batch=pad_completion_batch([one,two],0)
        self.assertEqual(batch['labels'][0][-1],-100);self.assertEqual(batch['attention_mask'][0][-1],0)

    def test_export_and_dry_run_without_torch_or_weights(self):
        index=self.folder/'index.jsonl'
        write_jsonl(index,[self.annotation(p,p) for p in ('train','validation','test')])
        directory=self.folder/'sft';report=export_annotations(index,directory,self.cfg)
        self.assertEqual(report['status'],'passed')
        training={'dataset_dir':str(directory),'audit_output':str(self.folder/'audit.json'),
                  'min_train_families':1,'min_validation_families':1}
        with patch.dict(sys.modules,{'torch':None,'transformers':None,'peft':None}):
            dry=run_lora_training(training,self.cfg,dry_run=True)
        self.assertEqual(dry['status'],'passed');self.assertFalse(dry['training_started']);self.assertFalse(dry['model_loaded'])

    def test_empty_data_is_blocked_without_creating_fake_pairs(self):
        training={'dataset_dir':str(self.folder/'empty'),'audit_output':str(self.folder/'audit.json')}
        dry=run_lora_training(training,self.cfg,dry_run=True)
        self.assertEqual(dry['status'],'blocked');self.assertEqual(dry['counts']['train']['records'],0)

    def test_edited_completion_requires_reexport(self):
        values=self.partitions();values['train'][0]['completion']=values['train'][0]['completion'].replace('数据库','数据表')
        report=audit_partitions(values,self.cfg)
        self.assertTrue(any('答案已改变' in e for e in report['errors']))

    def test_overwrite_export_rejected(self):
        index=self.folder/'index.jsonl';write_jsonl(index,[self.annotation('train','train')])
        out=self.folder/'sft';export_annotations(index,out,self.cfg)
        with self.assertRaisesRegex(ValueError,'非空'):export_annotations(index,out,self.cfg)

    def test_evaluation_handles_complete_and_failed_outputs(self):
        row=prepare_annotation(self.annotation('a','test'),self.cfg)
        good=evaluate_saved_predictions([row],[{'requirement_id':'a','prediction':row['completion']}],self.cfg)
        self.assertEqual(good['contract_valid_rate'],1)
        self.assertEqual(good['fact_state_accuracy_all_samples'],1)
        self.assertIsNone(good['existing_evidence_id_rate'])
        bad=evaluate_saved_predictions([row],[{'requirement_id':'a','error':'model unavailable'}],self.cfg)
        self.assertEqual(bad['json_valid_rate'],0);self.assertEqual(bad['fact_state_accuracy_all_samples'],0)
        self.assertEqual(bad['unknown_or_conflict_detection']['recall'],0)

    def test_training_partition_is_not_heldout_evaluation(self):
        row=prepare_annotation(self.annotation('a','train'),self.cfg)
        with self.assertRaisesRegex(ValueError,'留出指标'):
            evaluate_saved_predictions([row],[],self.cfg,partition='train')

if __name__=='__main__':unittest.main()
