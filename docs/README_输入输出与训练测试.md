# 需求基础模型：输入、输出与训练测试

更新：2026-11-30。以《银行业务需求说明书_姓名脱敏版.docx》说明一条样本；正式训练面向整个需求数据集。

## 1. 单条样本与整个数据集

**训练与测试采用相同输入字段、解析规则、提取器版本和31列特征；使用不同的需求记录。** 一个需求对应一行训练样本，文档里的5项功能不等于5份带独立工时标签的样本。

| 层次 | 输入 | 输出/监督目标 |
| --- | --- | --- |
| 批量数据入口 | 文档台账manifest.csv，每行含需求ID、家族ID、系统ID、文档路径、版本、估算时点 | 逐份处理，汇总成requirements.jsonl，一份需求一行 |
| LLM抽取层 | 已隔离历史工时与人员栏目的文档块、块ID、固定提示词和JSON Schema | 业务变更、规则、产品、数据路径、事实状态、证据ID、未知和冲突 |
| 工作量分类层 | 每条需求的31列特征：15列数值＋16列类别 | 两个独立输出：开发档位、测试档位，以及各档概率 |
| 监督标签 | 独立labels.csv，按需求ID关联 | development_hours、testing_hours，统一转换为档位 |

数据集包含N条需求时，分类器使用N行×31列的表格及对应的两组标签；训练过程可分批读取。批量打标是按文档逐条或按批处理，不是把所有文档拼成一个LLM上下文。测试输入不含答案，测试标签仅用于评价。

“打标”分两种：业务JSON可由LLM批量预标注、人工审核；开发/测试工时必须来自可信历史记录或统一口径的专家审核。缺失工时保留空值，不由LLM猜数充当真实标签。当前已导入18份PURE公开候选，但尚无核验双工时标签；本地银行Word是单案例演示，不是完整训练集。

## 2. 整体框架与推断流程

### 两层模型的输入接口

这里有前后串联的两种模型输入。第二层输入由第一层的结果加工得到，不要求用户额外提交一份特征文件。

| 接口 | 当前代码的数据形式 | 单条与批量 |
| --- | --- | --- |
| 第一层：LLM输入 | 原始DOCX先解析成document字典，再组织为messages中的文本；文本内含blocks（id、text）、system_id、Schema等 | 单条是一份需求的文本块；批量是逐份处理N份需求 |
| 第一层：LLM输出 | 业务JSON，含changes、business_rules、products、data_paths、facts等；程序补齐逐字证据与来源元数据并校验 | 每份需求对应一个结构化结果 |
| 第二层：分类器输入 | 程序从校验后的JSON和系统档案聚合31列特征；15数值＋16类别，非LLM隐藏向量/embedding | 单条1行×31列；批量N行×31列，开发/测试分类器共用该特征结构 |
| 第二层：分类器输出 | 开发档位及六档概率、测试档位及六档概率；训练未见档位需单独标记 | 单条一组双角色结果，批量N组结果 |

### 31列如何聚合出来

聚合是固定的特征工程函数`aggregate(ir, system_context)`：把**同一份需求内部的多项明细汇总成一行**。31列由当前版本预先定义，不是LLM自动决定维度，也不是把多份文档合成一个样本。

```text
changes / business_rules / products / data_paths → 按类型计数、产品ID去重
facts / conflicts / review_flags                → 取事实值、状态与标记
system_id＋估算时点 → 已审核系统档案             → 取系统驱动字段
                         ↓
                24列需求特征＋7列系统档案特征
                         ↓
                按固定列顺序组成一行31列输入
                         ↓
                 开发CatBoost / 测试CatBoost
```

银行案例中的具体映射如下。本次业务JSON由规则后端生成；符合相同Schema的LLM结果使用同一个聚合函数。

| 业务JSON或档案内容 | 聚合规则 | 特征与实际值 |
| --- | --- | --- |
| changes中C1、C2为business_rule且present | 筛选类型后计数 | business_logic_change_count＝2 |
| changes中C3为ui、C4为reporting、C5为data_exchange | 各自统计present项数 | ui_change_count＝1，reporting_item_count＝1，data_exchange_item_count＝1 |
| business_rules中R1～R6为present | 统计已明确规则项数 | business_rule_count＝6 |
| products中4个不同ID为present | 按产品ID去重后计数 | products_count＝4 |
| data_paths中一条present业务路径 | 统计路径项数 | data_paths_count_observed＝1 |
| 路径节点“个贷、数仓、FTP” | 路径节点集合去重 | systems_mentioned_count＝3，不能据此推断接口数 |
| facts.technical_interface_count为unknown/null | 保留未知值，增加known/state标记 | technical_interface_count＝null，technical_interface_known＝0，technical_interface_state＝unknown |
| facts.state_change为present | 读取状态字符串 | state_change_state＝present |
| conflicts非空 | 转换为是否存在冲突的0/1 | has_conflict＝1 |
| facts中5个字段为unknown/conflict | 统计固定事实字段，不数自由文本问题 | unknown_critical_count＝5 |
| 系统档案未提供有效审核版本 | 不补造系统属性 | system_profile_state＝unknown，system_profile_known_drivers_count＝0，其余系统驱动为unknown |

对应代码为[features.py](../src/effort_predictor/features.py)和[system_profiles.py](../src/effort_predictor/system_profiles.py)。`ui_objects_count_observed`目前复用UI变更计数，是观察代理量，不是已识别的真实页面数。聚合函数不做业务语义去重，规则/变更等重复项须在抽取和审核阶段合并；产品ID去重由程序执行。

最后由`learner_row()`把未知接口数量null变为-1，同时保留known＝0和state＝unknown，避免与“确认零接口”混淆。16个类别字段保留字符串，CatBoost通过cat_features参数识别；不会把unknown随意编号为某种复杂度。按`FEATURE_NAMES`固定顺序排列后进入分类器，训练、验证、测试和预测共用这套函数。

本例完整的31列学习层输入及顺序见[classifier_input.json](../outputs/readme_example/classifier_input.json)。这是初版人工设计的特征集合，会损失部分业务语义；特征是否足以解释工作量，需要用历史标签和留出测试验证，后续变更口径必须升级特征版本并重新生成数据。

训练时另配监督目标：LLM配人工审核业务JSON；两个分类器配开发/测试标签。监督目标不是待预测时还需提交的业务输入。

```mermaid
flowchart LR
    A[需求数据集台账] --> B[逐份文档解析与块定位]
    B --> C[隔离历史工时和人员栏目]
    C --> D[固定LLM抽取业务JSON]
    D --> E[Schema与原文证据校验]
    E --> F[程序聚合31列特征]
    S[估算时点已审核的系统档案] --> F
    F --> G[开发CatBoost]
    F --> H[测试CatBoost]
    G --> O[每份需求的双档位与概率]
    H --> O
    E --> R[业务分析与未知冲突报告]
    O --> R
    C -. 当前样例规则提取 .-> E
    F -. 分类器未训练 .-> U[正式预测null与单独规则演示]
```

组合模型＝**Qwen3-8B业务抽取＋程序特征聚合＋开发/测试两个CatBoost**。LoRA用于可选地改进抽取。不同系统的差异通过系统ID与有来源的架构、耦合、发布约束、测试环境、自动化回归等档案进入特征；资料不足保留unknown，不按系统名称直接乘工时系数。

## 3. 银行案例：实际输入和输出

业务内容：个人信贷系统增加小微企业贷款FTP优惠标识，涉及自动判断、属性变化后更新、借据详情展示、灵活日报查看和数仓下送。

本次实际运行后，得到5项业务变更、6条业务规则、4个适用产品、1条业务路径“个贷→数仓→FTP”。业务路径不代表物理接口数；接口数、复用程度、部分实现细节仍未知。模板“输入输出不涉及”与正文下送要求的冲突保留供复核。

分类器输入节选（完整31列见features.json）：

```json
{
  "business_rule_count": 6,
  "business_logic_change_count": 2,
  "ui_change_count": 1,
  "reporting_item_count": 1,
  "data_exchange_item_count": 1,
  "products_count": 4,
  "data_paths_count_observed": 1,
  "primary_system_id": "SYS-PL-001",
  "technical_interface_count": null,
  "technical_interface_known": 0,
  "has_conflict": 1,
  "system_profile_state": "unknown"
}
```

文档末尾开发3人天、测试1.5人天属于**历史预计标签**，换算为24/12人时，标签审核仍为pending。它们在抽取前隔离，不是模型预测，也不能直接作为已核验训练样本。

当前prediction.json的实际字段节选：

```json
{
  "extraction_backend": "rules",
  "learned_model": {
    "status": "not_trained",
    "development_prediction": null,
    "testing_prediction": null,
    "class_probabilities": null,
    "message": "尚未用历史样本训练开发/测试分类器。"
  }
}
```

另一个heuristic_demo字段给出人工系数演示：开发M＝(3,5]人天、测试S＝(1,3]人天。这不代表LLM或已训练分类器的预测。分类器训练后，相应正式字段才返回band、range及分角色概率；概率目前未校准，档位范围不是置信区间。

默认1人天＝8人时；档位为ZERO＝0、XS＝(0,1]、S＝(1,3]、M＝(3,5]、L＝(5,10]、XL＞10人天，均可在配置中调整。

## 4. 整个数据集的训练、验证、测试流程

```mermaid
flowchart TB
    A[多份需求文档与来源审核] --> B[去重并关联需求ID与家族ID]
    B --> C[人工审核的业务JSON标注]
    C --> D[固定家族隔离的训练/验证/测试划分]
    D --> E[在验证集评测预训练LLM基座]
    E --> F{是否需要且具备标注条件}
    F -->|需要| G[训练集QLoRA与验证loss选检查点]
    F -->|不需要| H[保留基座]
    G --> I[验证集选型并冻结提取版本]
    H --> I
    I --> IT[独立抽取test仅做评价]
    B --> J[独立的开发/测试工时标签]
    I --> K[prepare逐份抽取并生成固定特征]
    J --> K
    K --> L[split按估算时间与家族划分]
    L --> M[训练集拟合两个CatBoost]
    L --> N[验证集早停/选参/基线对照]
    L --> Q[跨时间家族与晚获得标签隔离]
    M --> V[冻结组合模型与系统档案快照]
    N --> V
    V --> T[独立test仅做最终评价]
    T --> O[分角色/分系统报告与推断部署]
```

LLM训练监督“文档→人工审核JSON”，只训练适配器、只对输出答案计算损失；分类器训练监督“31列特征→开发/测试档位”。两层各自的test均不得参与拟合、早停或选参；参与调优的评价集应视为validation。组合模型的最终test也必须排除用于训练LLM适配器的相同需求、家族和文档版本，需在台账中统筹审核，不能只依赖各模块内部检查。

分类器按时间划分而非强制随机比例：训练早于验证，最终测试更晚；同家族、同文档不同片段及近重复需求不跨分区。代码隔离完全重复内容，近重复需人工归族；跨截止时点的家族、截止后才可用的训练/验证标签进入quarantine。当前默认每角色至少20个训练家族、5个验证家族，训练至少两档，这只是工程下限。

## 5. 指标选取

开发和测试分别计算指标，不能合成一个“总准确率”掩盖角色差异。

| 对象 | 指标与当前代码字段 | 选取原因 |
| --- | --- | --- |
| 抽取格式 | JSON/契约通过率：json_valid_rate、contract_valid_rate | 判断结果能否进入后续流水线 |
| 抽取内容 | 规则/变更集合Micro-P/R/F1、事实状态和值准确率 | 检查遗漏、误增及事实状态；集合按类型/状态/证据匹配，是代理指标 |
| 证据与不确定性 | existing_evidence_id_rate、unknown_or_conflict_detection | 检查引用存在性和未知/冲突识别；引用存在不等于语义正确，仍需人工复核 |
| 分类主要指标 | macro_f1_observed_union ↑ | 减少多数档位主导；当前对真实或预测出现的类别取平均，须同时报告类别覆盖 |
| 错档程度 | mean_absolute_band_distance ↓、within_one_band_accuracy ↑ | 区分错一档和错多档；衡量档位距离，不是人时误差 |
| 低估风险 | severe_underestimate_rate_ge2 ↓ | 统计预测比真实低两档及以上的比例，如真实L、预测S |
| 错误定位 | per_class_recall、混淆矩阵、accuracy | 查看大需求漏判和档位偏向；accuracy只作辅助 |
| 概率质量 | multiclass_brier_sum ↓、log_loss ↓ | 检查概率分布质量，不等于已经完成概率校准 |
| 泛化与对照 | 按系统分组＋众数/文本TF-IDF逻辑回归基线 | 判断结构化模型是否有增益，暴露陌生系统限制；完整系统留出需另行组织 |

建议以Macro-F1和严重低估率共同判断模型，结合错档距离、类别样本数与分系统结果。没有审核留出集时不报告业务准确率；单份案例只能验证流程。当前预测目标是档位，因此本版不采用人时回归的MAPE/MMRE作为主要指标。

## 6. 快速使用与批量入口

本地根目录运行一份示例：

```powershell
.\.venv\Scripts\python.exe -X utf8 run.py demo --output outputs/readme_example
```

整个数据集入口用[文档台账模板](../data/manifests/manifest_template.csv)与[标签模板](../data/labels/labels_template.csv)。填入真实多份文档后，统一提取版本；以下是远程环境的命令格式，reviewed.csv等需先真实准备，日期按实际数据修改：

```bash
.venv-autodl/bin/python run.py prepare --manifest data/manifests/reviewed.csv --labels data/labels/estimated_verified.csv --extractor qwen-local --config configs/autodl.local.json --output data/processed/requirements.jsonl
.venv-autodl/bin/python run.py split --data data/processed/requirements.jsonl --train-end 2025-12-31T23:59:59+08:00 --validation-end 2026-06-30T23:59:59+08:00 --output data/splits
.venv-autodl/bin/python run.py train --split-dir data/splits --backend catboost --config configs/autodl.local.json --model-dir models/trained/effort-v001
.venv-autodl/bin/python run.py evaluate --data data/splits/test/requirements.jsonl --model-dir models/trained/effort-v001 --output outputs/eval/test.json
```

每份推断输出requirement.json（业务结构）、features.json（固定特征）、evidence.json（原文与位置）、prediction.json（双角色结果）、report.md（可读报告）及版本/隔离审计。可查看本次实际生成的[报告](../outputs/readme_example/report.md)、[特征](../outputs/readme_example/features.json)、[预测](../outputs/readme_example/prediction.json)。

LLM的标注导出、QLoRA命令、模型下载、API与目录管理见[完整手册](需求基础模型完整训练与推断手册.md)；31列定义见[特征字典](特征字典.md)。
