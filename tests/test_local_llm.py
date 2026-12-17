from __future__ import annotations
import copy
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from effort_predictor.common import load_config
from effort_predictor.local_llm import OWNED,assemble_ir,business_schema,extraction_messages,local_base_url,parse_json_object
from effort_predictor.model_tools import inspect_model,smoke_server
from effort_predictor.pipeline import analyze_document


class LocalLLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT/'pipeline/data/reference/银行业务需求说明书_姓名脱敏版.docx').is_file():
            raise unittest.SkipTest('银行原件未包含在代码迁移包中；本地证据检查需授权原件。')
        cls.cfg=load_config()
        cls.analysis=analyze_document(ROOT/'pipeline/data/reference/银行业务需求说明书_姓名脱敏版.docx','LLM-TEST','SYS-PL-001',cls.cfg)

    def test_business_schema_excludes_application_owned_fields(self):
        schema=business_schema()
        self.assertFalse(set(OWNED)&set(schema['properties']))
        self.assertEqual(set(schema['required']),set(schema['properties']))

    def test_program_attaches_exact_evidence_and_fixed_metadata(self):
        a=self.analysis
        business={k:copy.deepcopy(v) for k,v in a['requirement'].items() if k not in OWNED}
        result=assemble_ir(business,a['document'],'NEW-ID','SYS-PL-001',a['requirement']['provenance'])
        self.assertEqual(result['metadata']['requirement_id'],'NEW-ID')
        self.assertEqual(result['evidence'],a['requirement']['evidence'])

    def test_llm_cannot_override_provenance(self):
        a=self.analysis
        business={k:copy.deepcopy(v) for k,v in a['requirement'].items() if k not in OWNED}
        business['metadata']={'requirement_id':'invented'}
        with self.assertRaisesRegex(ValueError,'应用管理'):
            assemble_ir(business,a['document'],'ID','SYS-PL-001',a['requirement']['provenance'])

    def test_invented_block_reference_rejected(self):
        a=self.analysis
        business={k:copy.deepcopy(v) for k,v in a['requirement'].items() if k not in OWNED}
        business['changes'][0]['evidence_ids']=['B-NOT-EXISTS']
        with self.assertRaisesRegex(ValueError,'不存在'):
            assemble_ir(business,a['document'],'ID','SYS-PL-001',a['requirement']['provenance'])

    def test_local_endpoint_cannot_target_external_api(self):
        for bad in ('https://remote.example/v1','http://10.0.0.1:8080/v1','http://user:password@localhost/v1'):
            with self.assertRaises(ValueError):local_base_url(bad)
        self.assertEqual(local_base_url('http://127.0.0.1:8080/v1/'),'http://127.0.0.1:8080/v1')

    def test_full_markdown_fence_can_be_removed_but_not_extra_prose(self):
        self.assertEqual(parse_json_object('```json\n{"ok":true}\n```'),{'ok':True})
        with self.assertRaises(ValueError):parse_json_object('Analysis then {"ok":true}')

    def test_prompt_omits_target_answers_and_duplicate_cover(self):
        messages=extraction_messages(self.analysis['document'],self.cfg,'SYS-PL-001')
        value=json.loads(messages[1]['content'])
        self.assertTrue(value['blocks'][0]['text'].startswith('第 1 章'))
        self.assertNotIn('开发预计工作量',messages[1]['content'])
        self.assertNotIn('测试预计工作量',messages[1]['content'])

    def test_config_only_directory_is_not_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'config.json').write_text('{"model_type":"qwen2"}')
            (folder/'tokenizer.json').write_text('{}')
            (folder/'model.safetensors').write_bytes(b'')
            self.assertFalse(inspect_model(folder)['complete'])

    def test_gguf_header_does_not_prove_complete_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'partial.gguf'
            path.write_bytes(b'GGUF'+struct.pack('<IQQ',3,100,5))
            self.assertIsNone(inspect_model(path)['complete'])

    def test_http_smoke_works_without_global_proxy(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                assert data['response_format']['type']=='json_schema'
                body=json.dumps({'model':'test','choices':[{'message':{'content':'{"ready":true}'},'finish_reason':'stop'}],'usage':{'completion_tokens':5}}).encode()
                self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        try:
            cfg=copy.deepcopy(self.cfg)
            cfg['llm']['base_url']=f'http://127.0.0.1:{server.server_port}/v1'
            self.assertEqual(smoke_server(cfg)['status'],'passed')
        finally:
            server.shutdown();server.server_close();worker.join()

if __name__=='__main__':unittest.main()
