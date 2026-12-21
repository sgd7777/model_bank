# 需求特征抽取与人天档位分类

本项目从软件改造需求中抽取带有原文证据的工作项，再生成技术复杂度和 NESMA 候选特征。当前主流程使用 AutoDL 已部署的 **Qwen3-30B-A3B 完整 BF16 权重**，通过本地 Transformers 加载。个贷资料参与抽取前的检索。下游实现了开发和测试两个独立的决策树，当前六份需求用于核对入口和流程。

## 服务器与模型

已验证的 AutoDL 环境为 Ubuntu 22.04.5、Python 3.12.3、RTX 6000D（85,651 MiB）、PyTorch 2.8.0+cu128、Transformers 4.57.6。历史截图中 NVIDIA 驱动为 595.71.05，`nvidia-smi` 显示 CUDA 13.2，项目的 Torch CUDA 构建版本为 12.8。完整依赖和复核命令见[服务器与运行环境](deploy/README.md#服务器与运行环境)。

| 模型 | 运行方式 | 用途 |
| --- | --- | --- |
| Qwen3-30B-A3B | 完整 BF16 权重，GPU | 从需求正文生成带引文的工作项 |
| BGE-M3 | CPU，1024 维向量 | 表示查询与个贷知识片段 |
| BGE-reranker-v2-m3 | CPU | 对查询和候选知识片段逐对重排 |
| 开发与测试决策树 | 两个独立分类器，待正式训练 | 接收经复核的需求级特征，分别输出人天档位 |

当前使用冻结的模型权重。抽取优化通过语料、提示、检索和校验完成。

## 总体架构

![文档解析、检索增强抽取、人工复核与双决策树](docs/figures/system-architecture.svg)

| 问题 | 当前实现 |
| --- | --- |
| Word 和 PDF 能进入模型吗 | 支持 DOCX 正文和普通表格、带文字层的 PDF、TXT、Markdown 及 PURE 专用 XML。输入 Qwen 的是脱敏文本块及定位信息。扫描页需要先 OCR，截图、流程图、嵌套表格和 PDF 表格关系需要复核。原生 Excel、旧 DOC 和 OCR 当前未接入。 |
| 什么时候用个贷 RAG | `extract --mode rag` 按小节检索。显式标为个贷的小节使用个贷资料。存在显式系统标题时，其他系统的小节走通用抽取。没有局部系统标题时，当前回落到文档级个贷识别。 |
| 入库了什么 | 从两个本地资料目录扫描到 83 项，白名单纳入 10 份个贷背景文档，切为 350 片段。主题包含开发手册、菜单、流程、表关系、系统交互、接口、批处理和借据核算。知识库用于解释业务及系统边界。 |
| LLM 输出什么 | 每个工作项包含归属系统、工作项类型、改造动作、业务对象、原文块号、逐字引用、功能点候选类型、交互对端。程序负责证据校验、合并与计数。 |
| NESMA 用在哪里 | LLM 按应用边界辨认候选。程序保留出处、去重、标记冲突，再用 Estimated FPA 默认权重生成五类计数和加权特征。 |
| 人天怎样进入训练 | 文档特征和开发、测试人天标签在训练阶段按需求编号连接。两棵树分别给出人天档位。档位边界按配置读取。 |

## 当前模型架构

![个贷混合召回、Qwen 工作项抽取与 NESMA 特征生成](docs/figures/model-architecture.svg)

- **Qwen** 在 GPU 上运行，使用完整 BF16 权重和非思考模式。提示包含统一抽取规则、当前正文，以及按模式选择的个贷先验和检索片段。Qwen3-30B-A3B 是 MoE 模型，总参数 30.5B，每个 token 激活约 3.3B。[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3-30B-A3B)
- **RAG** 在 CPU 上用 BGE-M3 生成 1024 维归一化向量，与 BM25 结果融合，再用 BGE-reranker-v2-m3 重排。默认给 Qwen 最多四个片段。[BGE-M3](https://huggingface.co/BAAI/bge-m3) · [BGE 重排模型](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- **特征** 每份有效需求固定 24 列。Qwen 每段产生零到多个工作项，程序再用这些工作项计数。14 列记录技术工作项，4 列记录工作项总数及系统范围，5 列记录 NESMA 类型，1 列记录加权候选分。[输入到输出的算例与完整列字典](docs/model-method.md#3-qwen-从输入到-24-列输出)
- **RAG 优化** 用现有语料构建基线，优先检查业务词缺失、分片后半段召回和无相关片段时的误注入。检索指标和功能抽取指标分开对照。[入库依据与优化计划](docs/model-method.md#6-冻结模型时如何改进-rag)

## 入口与代码位置

| 阶段 | 入口 | 实现 |
| --- | --- | --- |
| 解析和路由 | `research plan` | [parsing.py](src/effort_predictor/parsing.py)、[sanitization.py](src/effort_predictor/sanitization.py)、[research_pipeline.py](src/effort_predictor/research_pipeline.py) |
| 个贷入库和检索 | `research build-corpus`、`research search` | [rag_corpus.py](src/effort_predictor/rag_corpus.py)、[rag_retrieval.py](src/effort_predictor/rag_retrieval.py) |
| 推理和聚合 | `research extract` | [离线加载](src/effort_predictor/offline_models.py)、[抽取提示](prompts/extract_evidence.txt)、[个贷先验](prompts/personal_lending_prior.txt)、[NESMA 候选账本](src/effort_predictor/nesma.py) |
| 抽取和检索评估 | `research score-extraction`、`research score-retrieval` | [extraction_metrics.py](src/effort_predictor/extraction_metrics.py) |
| 人天档位训练、推断和评估 | `research train`、`research predict`、`research evaluate` | [day_trees.py](src/effort_predictor/day_trees.py)、[classification_metrics.py](src/effort_predictor/classification_metrics.py) |

## 本地检查与 AutoDL 运行

```powershell
.\.venv\Scripts\python.exe run.py research plan --retrieve --output llm/outputs/research/rag-plan-bm25.json
.\.venv\Scripts\python.exe run.py research search --query "五级分类调整 审批" --k 4
.\.venv\Scripts\python.exe run.py research feature-schema
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

`plan --retrieve` 使用与正式抽取相同的路由和查询构造，输出工作段、正文块号和召回出处。该命令只跑 BM25。带 `--hybrid` 的 `search` 和 `extract --mode rag` 才加载 BGE 模型。

```bash
.venv-autodl/bin/python run.py research doctor
.venv-autodl/bin/python run.py research smoke --document /path/to/approved-document.md
.venv-autodl/bin/python run.py research extract --documents /path/to/approved-documents --mode rag
```

默认权重父目录来自 [research.json](configs/research.json)，也可通过 `MODEL_WEIGHTS_ROOT` 或 `--weights` 指定。可选 `plain`、`prior`、`rag` 三种模式。默认 `prior`。添加 `--stability` 后运行固定五种子试验。输出默认位于 `llm/outputs/research`。

### PyCharm 跳转

项目采用 `src` 布局。将 `src` 标为 **Sources Root**，将 `tests` 标为 **Test Sources Root**，即可让 IDE 索引 `effort_predictor`。日常本地编辑和测试可使用 `.venv\Scripts\python.exe`。GPU 运行配置选 AutoDL 项目 venv，并映射到远程项目根目录。若当前文件仍沿用旧索引，可重新加载项目。[PyCharm 项目结构](https://www.jetbrains.com/help/pycharm/configuring-project-structure.html)

本地依赖和可编辑安装可由 `scripts/setup_local.ps1` 配置。原有 CatBoost 实验入口保留兼容，只在使用该实验时安装 `requirements-training.txt`。当前主线和 AutoDL 推理环境不需要 CatBoost。

## 状态与交接

[研究与部署状态](docs/research-status.md)记录了已验证的服务器配置和实验边界。[部署手册](deploy/README.md)包含内网迁移及依赖检查。用 `python deploy/scripts/package_project.py` 打包代码和两张图。实际需求、标签、模型权重、知识库与检索产物保存在本地排除路径。
