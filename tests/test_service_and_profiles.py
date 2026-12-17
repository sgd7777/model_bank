import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, ProxyHandler, build_opener
from urllib.error import HTTPError

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from effort_predictor.common import ROOT,load_config,write_json,digest
from effort_predictor.service import make_server
from effort_predictor.system_profiles import resolve_system_context,feature_values
from effort_predictor.parsing import parse_document
from effort_predictor.local_llm import verify_adapter


class SystemProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'catalog.json'
        self.config=load_config();self.config['system_profiles']={'path':str(self.path)}
        self.profile={'system_id':'S1','profile_version':'v1','review_status':'verified',
                      'effective_from':'2025-01-01T00:00:00+08:00','reviewed_at':'2025-02-01T00:00:00+08:00',
                      'drivers':{'coupling_level':{'state':'present','value':'high','evidence_ids':['E1'],'assessment_basis':'人工核验的跨系统依赖清单'}},
                      'evidence':[{'id':'E1','source':'system-design','source_version':'v1'}]}

    def save(self,profiles=None):
        write_json(self.path,{'schema_version':'system-profile-v1','profiles':profiles or [self.profile]})

    def test_future_review_cannot_leak_into_historical_prediction(self):
        self.save()
        context=resolve_system_context('S1',self.config,'2025-01-10T00:00:00+08:00')
        self.assertEqual(context['state'],'unknown')
        self.assertEqual(feature_values(context)['system_profile_known_drivers_count'],0)

    def test_reviewed_driver_has_evidence_and_does_not_invent_other_drivers(self):
        self.save()
        context=resolve_system_context('S1',self.config,'2025-03-01T00:00:00+08:00')
        values=feature_values(context)
        self.assertEqual(values['system_coupling_level'],'high')
        self.assertEqual(values['system_architecture_type'],'unknown')
        self.assertEqual(values['system_profile_known_drivers_count'],1)

    def test_overlap_requires_review(self):
        self.save([self.profile,copy.deepcopy(self.profile)])
        self.assertEqual(resolve_system_context('S1',self.config,'2025-03-01T00:00:00+08:00')['state'],'conflict')

    def test_missing_historical_time_never_uses_current_profile(self):
        self.save()
        self.assertEqual(resolve_system_context('S1',self.config,'')['reason'],'historical_estimation_time_missing')

    def test_coupling_without_assessment_basis_rejected(self):
        self.profile['drivers']['coupling_level'].pop('assessment_basis');self.save()
        with self.assertRaisesRegex(ValueError,'核验依据'):
            resolve_system_context('S1',self.config,'2025-03-01T00:00:00+08:00')


class SourceAndAdapterTests(unittest.TestCase):
    def test_pure_xml_parser_keeps_source_requirement_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sample.xml'
            path.write_text('<req_document><title>EXAMPLE</title><req id="R1"><text_body>系统应支持对账。</text_body></req></req_document>',encoding='utf-8')
            parsed=parse_document(path)
            self.assertTrue(any('对账' in block['text'] for block in parsed['blocks']))
            self.assertEqual(parsed['blocks'][1]['locator']['source_requirement_id'],'R1')

    def test_text_parser_preserves_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sample.txt';path.write_text('系统应校验金额。\n系统应记录操作。',encoding='utf-8')
            self.assertEqual(len(parse_document(path)['blocks']),2)

    def test_deployment_status_preserves_failed_download_state(self):
        from effort_predictor.model_tools import deployment_status
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write_json(root/'llm/outputs/deployment/download_status.json',{'state':'failed','updated_at':'2026-10-22','error':'timeout'})
            config=load_config();config['llm'].update(local_model_path='models/example.gguf',base_url='http://127.0.0.1:1/v1')
            with patch('effort_predictor.common.ROOT',root):result=deployment_status(config)
            self.assertEqual(result['status'],'download_failed_partial_retained')

    def test_adapter_file_tampering_is_rejected_before_model_load(self):
        from effort_predictor.llm_training import contract_hashes
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            for name in ('adapter_model.safetensors','adapter_config.json'):(target/name).write_bytes(b'fixture')
            hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in target.iterdir()}
            source={'repo_id':'Qwen/Qwen3-8B','revision':'a'*40}
            settings={'adapter_revision':digest(hashes)}
            write_json(target/'adapter_manifest.json',{'base_model_repo_id':source['repo_id'],'base_revision':source['revision'],
                       'adapter_revision':digest(hashes),'files_sha256':hashes,**contract_hashes()})
            verify_adapter(target,settings,source)
            (target/'adapter_model.safetensors').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'校验失败'):verify_adapter(target,settings,source)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.env=patch.dict(os.environ,{'REQUIREMENT_API_KEY':''});self.env.start();self.addCleanup(self.env.stop)
        self.server=make_server('127.0.0.1',0,load_config(),Path(self.tmp.name),'rules')
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.addCleanup(self.close)
        self.base=f'http://127.0.0.1:{self.server.server_port}'
        self.client=build_opener(ProxyHandler({}))

    def close(self):
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=2)

    def post(self,payload):
        request=Request(self.base+'/v1/analyze',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'},method='POST')
        return self.client.open(request,timeout=20)

    def test_actual_word_upload_runs_document_pipeline(self):
        path=ROOT/'pipeline/data/reference/银行业务需求说明书_姓名脱敏版.docx'
        if not path.is_file():self.skipTest('Private example excluded from code-only deployment package')
        with self.post({'filename':'sample.docx','requirement_id':'API-TEST','content_base64':base64.b64encode(path.read_bytes()).decode()}) as response:
            result=json.load(response)
        self.assertEqual(result['prediction']['learned_model']['status'],'not_trained')
        self.assertEqual(len(result['requirement']['changes']),5)
        self.assertEqual(len(result['features']['values']),31)
        self.assertTrue((Path(self.tmp.name)/result['run_id']/'report.md').is_file())

    def test_health_does_not_claim_real_llm_generation(self):
        with self.client.open(self.base+'/health') as response:health=json.load(response)
        self.assertFalse(health['llm_generation_verified'])

    def test_text_upload_works_without_private_source_document(self):
        with self.post({'filename':'example.txt','content_base64':base64.b64encode('仅供接口检查的合成需求：显示访客预约。'.encode()).decode()}) as response:
            result=json.load(response)
        self.assertEqual(result['prediction']['learned_model']['status'],'not_trained')
        self.assertIn('unsupported_document_for_rule_profile',result['prediction']['review_flags'])

    def test_api_does_not_accept_server_path_or_effort_labels(self):
        with self.assertRaises(HTTPError) as result:self.post({'document_path':'C:/secret','development_hours':10})
        self.assertEqual(result.exception.code,422)

    def test_external_bind_requires_key(self):
        with self.assertRaisesRegex(ValueError,'REQUIREMENT_API_KEY'):
            make_server('0.0.0.0',0,load_config(),Path(self.tmp.name))


if __name__=='__main__':unittest.main()
