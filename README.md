# 需求特征抽取与人天档位分类

当前入口是 `python run.py research`。本地 PyCharm 编辑代码，AutoDL 使用已部署的完整 Qwen3-30B-A3B BF16 权重。部署进展见 [当前状态](docs/research-status.md)，服务器和内网迁移见 [部署手册](deploy/README.md)。

```mermaid
flowchart LR
    A[需求文档] --> B[正文解析与标签隔离]
    B --> C[按功能章节拆分]
    K[个贷知识库] --> R[BGE-M3 召回与 BGE 重排]
    R --> D[Qwen3 抽取工作项与逐字证据]
    C --> D
    D --> E[技术计数与 NESMA 候选计数]
    E --> F[人工复核后的需求特征]
    L[独立开发与测试人天标签] --> T[两棵决策树]
    F --> T
    T --> G[开发档位和测试档位]
```

| 层 | 入口或模块 |
| --- | --- |
| 数据 | `data/documents/<需求编号>.docx`、`data/labels.csv` |
| 模型 | `configs/research.json`、`offline_models.py` |
| 个贷 RAG | `rag_corpus.py`、`rag_retrieval.py` |
| 证据、特征、稳定性 | `research_pipeline.py`、`prompts/extract_evidence.txt` |
| 抽取与检索评估 | `extraction_metrics.py` |
| 人天分类及独立评估 | `day_trees.py`、`classification_metrics.py` |

## 当前使用

```powershell
.\.venv\Scripts\python.exe run.py research plan
.\.venv\Scripts\python.exe run.py research search --query "五级分类调整 审批" --k 4
```

`plan` 只读取本地文档并汇报覆盖范围。默认检索使用 BM25。在已经配置模型文件的环境中，可加 `--hybrid` 启用 BGE-M3 和重排。

```bash
.venv-autodl/bin/python run.py research doctor
.venv-autodl/bin/python run.py research smoke --document /path/to/approved-document.md
.venv-autodl/bin/python run.py research extract --documents /path/to/approved-documents --mode rag
```

权重父目录通过 `MODEL_WEIGHTS_ROOT` 或 `--weights` 指定。三种抽取方式为 `plain`、`prior`、`rag`。同一检索库和模型可以添加 `--stability` 执行固定五种子试验。输出放在 `llm/outputs/research`。开发和测试分类只接收已复核特征与人天数据。历史接口由 `python run.py --help` 查询。

本地需求、标签、知识库、模型与产物皆在 Git 排除路径中。代码包由 `python deploy/scripts/package_project.py` 生成。
