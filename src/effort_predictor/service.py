"""Single-worker document analysis API; does not expose a chat endpoint."""
from __future__ import annotations

import base64
import binascii
import hmac
import ipaddress
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
from urllib.parse import unquote
import uuid
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from .common import read_json
from .pipeline import predict_document

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_REQUEST_BYTES = 36 * 1024 * 1024
SUFFIXES = {'.docx', '.pdf', '.txt', '.md', '.xml'}


def make_server(host, port, config, output_root, extractor='rules', model=None):
    key = os.environ.get('REQUIREMENT_API_KEY', '')
    try:
        loopback = host == 'localhost' or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback and not key:
        raise ValueError('对外监听必须通过环境变量设置 REQUIREMENT_API_KEY；优先使用本机地址和SSH隧道。')
    lock = threading.Semaphore(1)
    output_root = Path(output_root)
    if model is not None:
        config = model.inference_config()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Request paths and filenames are not logged; they can contain private data.
            pass

        def send_json(self, status, body):
            data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            return not key or hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + key)

        def do_GET(self):
            if self.path != '/health':
                return self.send_json(404, {'error': 'unknown_endpoint'})
            self.send_json(200, {'status': 'ready', 'task': 'requirement_document_analysis',
                                'extractor': extractor, 'classifier_loaded': model is not None,
                                'llm_generation_verified': False,
                                'notice': '健康检查不加载LLM；须提交文档验证实际推断。'})

        def do_POST(self):
            if self.path != '/v1/analyze':
                return self.send_json(404, {'error': 'unknown_endpoint'})
            if not self.authorized():
                return self.send_json(401, {'error': 'unauthorized'})
            if not lock.acquire(blocking=False):
                return self.send_json(429, {'error': 'analysis_busy', 'retry': '稍后重试；GPU分析串行执行。'})
            try:
                if self.headers.get('Transfer-Encoding'):
                    raise ValueError('请提供Content-Length，不支持分块传输。')
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0 or length > MAX_REQUEST_BYTES:
                    return self.send_json(413, {'error': 'request_size_invalid'})
                self.connection.settimeout(30)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError('上传内容不完整。')
                if self.headers.get('Content-Type', '').split(';')[0] == 'application/json':
                    payload = json.loads(raw)
                    if not isinstance(payload, dict):
                        raise ValueError('JSON请求必须是对象。')
                    allowed = {'filename', 'content_base64', 'requirement_id', 'system_id', 'as_of'}
                    if set(payload) - allowed:
                        raise ValueError('请求含不支持字段；不能提交服务器文件路径或工时标签。')
                    content = base64.b64decode(payload['content_base64'], validate=True)
                else:
                    payload = {'filename': unquote(self.headers.get('X-File-Name', '')),
                               'requirement_id': unquote(self.headers.get('X-Requirement-Id', 'REQ-API')),
                               'system_id': unquote(self.headers.get('X-System-Id', 'unknown')),
                               'as_of': self.headers.get('X-Estimation-As-Of')}
                    content = raw
                if not content or len(content) > MAX_FILE_BYTES:
                    return self.send_json(413, {'error': 'document_size_invalid'})
                suffix = Path(payload['filename']).suffix.lower()
                if suffix not in SUFFIXES:
                    raise ValueError('仅支持DOCX、文本型PDF、TXT、MD和PURE XML；扫描件需先OCR复核。')
                requirement_id = payload.get('requirement_id', 'REQ-API')
                system_id = payload.get('system_id', 'unknown')
                if any(not isinstance(v, str) or not v.strip() or len(v) > 150 for v in (requirement_id, system_id)):
                    raise ValueError('需求和系统编号须为非空短字符串。')
                as_of = payload.get('as_of')
                if as_of is not None and not isinstance(as_of, str):
                    raise ValueError('as_of须为含时区的ISO8601字符串。')
                run_id = uuid.uuid4().hex
                output = output_root / run_id
                with tempfile.TemporaryDirectory(prefix='requirement-upload-') as tmp:
                    source = Path(tmp) / ('document' + suffix)
                    source.write_bytes(content)
                    prediction = predict_document(source, requirement_id, system_id, config, output,
                                                  extractor, model, as_of)
                self.send_json(200, {'run_id': run_id, 'prediction': prediction,
                                     'requirement': read_json(output / 'requirement.json'),
                                     'features': read_json(output / 'features.json'),
                                     'evidence': read_json(output / 'evidence.json')})
            except (ValueError, TypeError, KeyError, UnicodeError, binascii.Error, BadZipFile, ParseError) as error:
                self.send_json(422, {'error': 'analysis_rejected', 'detail': str(error)})
            except (ImportError, OSError, RuntimeError) as error:
                self.send_json(503, {'error': 'runtime_unavailable', 'detail': str(error)})
            finally:
                lock.release()

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def serve(host, port, config, output_root, extractor='rules', model=None):
    server = make_server(host, port, config, output_root, extractor, model)
    print(f'需求文档分析服务：http://{host}:{server.server_port}/v1/analyze；后端={extractor}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
