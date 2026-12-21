# 单份抽取与完整实验手册

以下命令都从仓库根目录运行。Windows 本地解释器用于解析、复核和分类器。使用 AutoDL 或内网 GPU 解释器运行 Qwen。[GPU 环境与权重路径](../deploy/runtime.md)

## 1. 先检查文档能读到什么

| 需求交付形式 | 当前读取范围 | 需要怎么准备 |
| --- | --- | --- |
| DOCX 正文、Word 普通表格 | 读取段落与表格单元格里的文字，保留块号和表格位置 | 一般可直接用。嵌套表格标记为 `nested_table_not_parsed` |
| Excel 单独交付，含 XLSX、XLS、XLSM 或 CSV | 未接入需求解析。指定单文件会明确报错，批量只枚举已支持的扩展名 | 把相关工作表的表头和行转成普通 Word 表格或 Markdown，写明工作表名、单元格范围、数值单位和公式产生的关键规则 |
| Word 中粘贴 Excel 区域 | 普通 Word 表格可读。粘贴为 Excel 对象、链接或图标时，程序不会打开工作簿 | 选择粘贴为普通表格，或把相关内容整理进同一需求的文字稿。检测到内嵌对象会在 `issues` 记 `embedded_objects_not_parsed` |
| Word/PDF 中的图片、截图、流程图 | Qwen3-30B-A3B 在本项目只接收文本。程序能读图旁正文，图片本身不做 OCR，也不理解箭头 | 关键字段和界面规则先 OCR 并核对。流程图整理成「节点、触发、条件、去向」。把核对过的文字放进对应业务小节并保留原页或图号 |
| 文字型 PDF | 读取文本行和页号，PDF 表格仍需核对行列关系 | 用 `plan` 检查页和内容。有内容但无可提取文字的页会报页号。混合页只送可提取文字，`images_unread_requires_ocr` 需要复核 |
| UTF-8 Markdown/TXT、约定格式的 PURE XML | 可读取文字，定位到行或 XML 元素 | Excel 和图片补录可以汇总进一份 Markdown。旧 DOC 须先转换 |

同一个需求只提交一份主文件。附件里有关键内容时，按业务小节并入主文件。原文件大小目前上限 25 MiB，PDF 上限 200 页。超限时先整理成一份保留完整改造证据的文字稿。单独抽查拆出的章节时不可把各部分重复配上整份需求的人天。

## 2. 第一次只跑一份需求

### 2.1 在 Windows 查看分片，无需模型

把 `REQ-004` 换成已有文档的文件名。`--document` 指向一份文件，文件名去掉扩展名就是 `request_id`。

```powershell
.\.venv\Scripts\python.exe run.py research plan --document data/documents/REQ-004.docx --show-blocks --output llm/outputs/research/REQ-004-input.json
```

结果里的 `input_parts` 按实际抽取顺序列出所有分片。每个分片都有 `title`、`block_count`、`blocks`、位置信息和是否走个贷的 `loan_scope`。`query_preview` 是个贷可用的检索查询，表示准备阶段会怎样构词。加 `--retrieve` 可预览本地 BM25 候选，仍无需 GPU。输出文件含脱敏需求正文，留在本地或获准处理该资料的环境。

本地对 `REQ-004` 的预览观察到一个分片有 52 块正文，对应的查询是 129 个字符。`REQ-006` 有九个分片，其中一个分片有 81 块正文，其查询为 121 个字符。这两个数字分别看 `block_count` 和 `query_preview`，用于检查模型输入和检索取材各覆盖了多少。

### 2.2 在 AutoDL 只跑 Qwen

使用已准备的 Python 和允许在该服务器运行的脱敏文档。下面两条命令中，第二条负责完整单份抽取。它不读取人天标签，不训练分类器。

```bash
cd /root/autodl-tmp/model_to_gzb
.venv-autodl/bin/python run.py research extract \
  --document data/documents/REQ-004.docx \
  --mode plain \
  --output llm/outputs/research/REQ-004-plain.jsonl
```

`plain` 是只用当前文档与通用抽取提示的基线。`prior` 在适用的个贷分片上加固定先验提示，仍不加载 BGE。`rag` 再加混合检索和 BGE 重排，要求目标环境已经准备好经核对的索引。

如果从 PyCharm 的 SSH 解释器启动，可复制已有的 `AutoDL Extract` 运行配置。脚本仍选 `deploy/scripts/run_research.py`，工作目录用远程仓库根目录，参数填 `extract --document data/documents/REQ-004.docx --mode plain --output llm/outputs/research/REQ-004-plain.jsonl`。运行配置的 `--document` 指向远程文件。

```bash
.venv-autodl/bin/python run.py research extract \
  --document data/documents/REQ-004.docx \
  --mode rag --corpus llm/outputs/rag_local \
  --output llm/outputs/research/REQ-004-rag.jsonl
```

先运行 `plain`，用同一份原文跑 `prior`、`rag` 后才能比较本次差异。默认温度 0、种子 42。一个文档可能分成多个 Qwen 调用，每段无效时最多重试一次。`--stability` 会跑五个固定种子，初次检查可省略。`doctor` 用于检查权重，`smoke` 用短片段测试模型可否调用。

没有显式 `--output` 时，单文档默认写 `llm/outputs/research/features-REQ-004-plain.jsonl`，结尾随模式与稳定性选项变化。整目录模式仍写 `features-plain.jsonl` 等。做对照实验时给各轮独立文件名。

### 2.3 查看模型究竟提取了什么

```bash
.venv-autodl/bin/python -m json.tool --json-lines --no-ensure-ascii llm/outputs/research/REQ-004-plain.jsonl
```

也可以在 PyCharm 中打开这个 JSONL 文件。每行对应一份需求，并包含下面的信息。

| 字段 | 读法 |
| --- | --- |
| `items` | 校验归并后的工作项。依次看归属、技术类型、动作、对象、块号、引句、功能点类型与对端系统 |
| `evidence_locators` | 用块号回到原文的段落、表格单元或 PDF 页行 |
| `features` | 24 列固定聚合特征。`fx_query=2` 表示两条被计入的查询工作项。解释见[模型方法](model-method.md#3-qwen-从输入到-24-列输出) |
| `nesma` | 功能点待选、冲突、取证位置与加权计数 |
| `issues` | 文档解析中的图片、内嵌对象等覆盖问题 |
| `retrieval` | 每段传给模型的知识片段 ID、出处、检索分数。在 `plain` 中 `chunks` 为空 |
| `complete`、`runs` | 所有计划运行是否通过格式与证据校验，失败分片和原因。业务覆盖仍需看原文 |
| `extraction_quality` | 默认 `pending`。完成业务复核后才可作为训练特征 |

`plain` 的单份输出可以独立阅读。若已有人工工作项金标，可以只为这一份算提取指标；单份分数主要帮助定位错漏。实测的 `items` 要以实际 GPU 输出为准。

## 3. 长文档中的「分片」「块」「前六块」

- **块** 是解析器产出的最小取证单元。Word 中通常是正文一个段落，或表格某个单元格内的一段文字。PDF 中通常是一个提取文本行。表格的一行可以产生多个块，六块也可能都属于一行表格。
- **分片** 是一次推理发送的完整正文范围。当前规则识别到显式「第 3 章」时，使用该章直到下一章。如果找到 `3.2.x` 功能小节，则依相应标题分组，并略过这些详细小节之前的章首概述。没有显式第三章时从清洗后的正文开始分组。格式和章节名有变体时，先核对预览。
- **长小节会拆成多个分片。** 分片通常按约 3,500 字符预算拆，计入每块开销，并尽量保持同一表格行在同一片。单个超长段落或表格行可能超预算，因此先看 `block_count` 和正文。标题取小节首块的前 180 字符，续片沿用同一标题。续片的正文接着往后处理。
- **前六块只负责构造 RAG 查询。** 每个个贷分片用自己的标题 + 自己的前六块，合计截取 650 字符。该分片全部正文交给 Qwen，包含第七块及之后的内容。`--show-blocks` 可并排查看 `query_preview` 和完整的 `blocks`。
- **举个长文档例子。** 一节 35 块拆成 12、12、11 块时，Qwen 获得三次正文输入。三次 RAG 查询分别使用块 1–6、13–18、25–30 及同一标题。剩余块依然用于抽取，但里面独有的术语可能没参与检索。这就是后半段召回需要单独评估的原因。分片长度受字符预算及表格行边界影响，实际块数会变。

需求如果把关键工作放在第三章以外、图片、附件或跨分片的表格说明里，预览后先按业务小节整理主文件，保持标题、表头和适用上下文。这样可以让模型读到规则的完整证据。

## 4. 完整实验的文件布局

同一份需求的文件名、特征 JSONL 和两份 CSV 里的 `request_id` 必须一致。工作目录按下面组织。使用实际资料和经人工复核的标签。

```text
model_to_gzb/
├── data/
│   ├── documents/               每个需求一份，文件名等于 request_id
│   ├── labels.csv               开发与测试的人天
│   ├── partitions.csv           需求家族、分区、标签口径及质量
│   └── gold/
│       ├── extraction.jsonl     可选，人工工作项与计数金标
│       └── retrieval-at4.jsonl  可选，人工相关片段和实验召回
└── llm/outputs/
    ├── rag_local/               个贷语料索引
    └── research/
        ├── features-rag.jsonl            批量抽取
        ├── features-rag-reviewed.jsonl   人工复核后的同批特征
        └── trees-v1/                     分类模型及验证报告
```

`data/labels.csv` 的 CSV 表头见[人天表模板](../data/effort-labels.template.csv)。

```csv
request_id,development_days,testing_days
```

`data/partitions.csv` 的 CSV 表头见[分区表模板](../data/partitions.template.csv)。

```csv
request_id,family_id,split,label_kind,scope_version,label_quality
```

三组文档可以留在同一个 `data/documents/` 下。分类用 `partitions.csv` 的 `split` 字段识别各组，目录名称不参与分区。

- `development_days` 和 `testing_days` 为人天，可填小数。确实为 0 的工作量填 0，缺失留空。每条训练、验证和测试记录至少有一个已核验的角色标签，缺失的角色不会计入该角色的拟合或评价。
- `split` 填 `train`、`validation`、`test`。修订版、共享业务方案、同一母需求的子需求划进同一个 `family_id`，全家族放在同一个分区。完全重复的正文先选一个版本。可按需求时间先后分配家族，最新一批家族留作一次性的测试。
- 默认训练口径是 `label_kind=estimated`、`scope_version=SCOPE_V1`、`label_quality=verified`。标签口径需与训练前确定的[训练配置](../configs/default.json)一致。`verified` 表示人天与范围确实经过人工核验。
- 每个角色默认至少 20 个有效训练家族和 5 个有效验证家族，训练集至少两个档位。测试集要留独立家族。现有六份需求可以做抽取和人工复核，数量达不到正式训练的门槛。

## 5. 训练、验证、锁定测试

### 5.1 批量抽取并复核

```bash
.venv-autodl/bin/python run.py research extract \
  --documents data/documents --mode rag \
  --output llm/outputs/research/features-rag.jsonl
```

人工对照 `items`、`issues`、`evidence_locators` 和需求原文逐份复核。需要补内容时先补文字稿或纠正抽取，再核对聚合。保留原始结果，另存 `features-rag-reviewed.jsonl`。只有实际复核通过的条目在复核文件里将 `extraction_quality` 从 `pending` 改为 `verified`。保留 `complete`、正文指纹和管线指纹。要进入同一实验的需求统一使用同一提示、模型、语料、模式和采样设置。

### 5.2 训练只用训练集，报告验证集

以下以 AutoDL 为例。拿到经核对的 JSONL 后，Windows 本地也能运行这两个分类命令，将解释器换成 `.\.venv\Scripts\python.exe` 即可。分类训练和测试不加载 Qwen 或 BGE。

```bash
.venv-autodl/bin/python run.py research train \
  --results llm/outputs/research/features-rag-reviewed.jsonl \
  --labels data/labels.csv \
  --partitions data/partitions.csv \
  --model-dir llm/outputs/research/trees-v1
```

文件可以包含全量需求，程序根据 `split` 分配拟合和验证。不在学习阶段读取测试人天进行打分。结果 `day_trees.json` 保存两棵树和输入列，`validation_metrics.json` 保存验证指标。每次重训使用新的模型目录。

### 5.3 固定方案后评估测试集

```bash
.venv-autodl/bin/python run.py research evaluate \
  --results llm/outputs/research/features-rag-reviewed.jsonl \
  --labels data/labels.csv \
  --partitions data/partitions.csv \
  --model-dir llm/outputs/research/trees-v1 \
  --output llm/outputs/research/trees-v1-test.json
```

这一步只计算 `test` 分区。程序检查测试需求、家族和正文指纹与训练或验证有无重叠。训练与评估传入的特征、标签与分区表应覆盖相同 ID。若只提交测试集，三份输入都须只含这一批。新需求用同一抽取配置生成特征后，可以用 `research predict --results <单份或批量JSONL> --model-dir <模型目录>` 查看开发和测试各自的 `band` 与档位边界。当前档位单位为人天。

## 6. 指标怎么读

| 想回答的问题 | 应看的输出 |
| --- | --- |
| Qwen 抽到的工作项对不对 | 工作项 Precision 表示提取项里有多少匹配人工标注，Recall 表示人工标注里有多少被找回，F1 平衡两者。严格匹配使用归属、类别、动作、对象、对端五元组 |
| 功能点、归属和引文对不对 | `nesma_candidates`、`direct_systems`、`evidence_location` 分别计算 F1。证据定位需匹配工作项及块号。逐字引句真实性单独由解析校验检查 |
| 各列数量偏差多少 | `count_mae` 是有有效数值样本的平均绝对误差。同步看 `evaluated` 与 `annotated`。无效或遗漏需求会拉低 `valid_rate`，在工作项 Recall 中计为遗漏 |
| RAG 找到背景了吗 | Recall@4 是相关片段中有多少进入前四，Hit@4 是是否至少命中一条，MRR@4 看第一个命中的排名。已确认没有相关片段的查询单独看误注入率 |
| 开发和测试分档准不准 | 两个角色分别看六档的 Precision、Recall、F1、`support` 和混淆矩阵。对照实验优先比较 `all_bands.macro_f1`，固定用同六档作平均分母。混淆矩阵的行是真实档、列是预测档 |

可按下面命令单独运行前两层的评价。它们读取已经生成和人工核对的结果，运行时无需 GPU。

```powershell
.\.venv\Scripts\python.exe run.py research score-extraction --results llm/outputs/research/REQ-004-plain.jsonl --gold data/gold/extraction-REQ-004.jsonl --output llm/outputs/research/REQ-004-extraction-score.json
.\.venv\Scripts\python.exe run.py research score-retrieval --results data/gold/retrieval-at4.jsonl --output llm/outputs/research/retrieval-score.json
```

抽取金标每行写 `request_id`、`review_status=verified`、人工 `items`，并可附人工 `features`。工作项字段和模型输出一致。用单份结果时把金标限定到同一份。检索标注每行写 `review_status=verified`、人工确认相关的片段 ID 列表 `relevant`，以及方案实际注入的 `retrieved`，按排序保留前四条。人工确认没有相关片段时 `relevant=[]`。尚未审核的查询先不计分。需要比较 RAG 增益时，在同一批输入、分区及金标上重复 `plain` 与 `rag` 流程。
