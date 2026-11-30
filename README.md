# 需求基础模型（model_bank）

将银行等业务需求文档转为**有证据的业务结构**，再用固定特征分别预测**开发、测试工作量档位**。

组合框架：Qwen3-8B业务抽取 → 程序校验与31列特征聚合 → 两个独立CatBoost分类器。LoRA用于可选改进抽取质量。

> 当前为v0.3研究原型。本地样例实际使用规则后端，正式分类器为`not_trained`、预测为`null`；M/S只是人工规则演示。尚未给出真实业务准确率或完成8B GPU训练的结论。

## 1. 输入与输出

| 阶段 | 输入 | 输出 |
| --- | --- | --- |
| 文档解析 | DOCX、文本PDF、TXT、MD、PURE XML | 带来源位置编号的文本块；图片/缺失内容标记复核 |
| LLM抽取 | 文本块＋固定提示词＋JSON Schema | 业务JSON：变更、规则、产品、路径、事实状态、证据引用、未知与冲突 |
| 特征聚合 | 校验后的业务JSON＋估算时点已审核的系统档案 | 一份需求一行31列：15数值＋16类别 |
| 双角色分类 | 同一行31列特征 | 开发档位、测试档位、分角色概率及复核状态 |

训练与测试采用**相同输入格式、提取器版本和特征处理，使用相互隔离的需求记录**。批量入口是文档台账：N份需求逐份处理为N行特征，不将整个数据集拼成一个LLM上下文。工时标签单独关联，待预测时不作为输入。

## 2. 整体框架与特征聚合

```mermaid
flowchart LR
    A[需求文档数据集] --> B[逐份解析与历史工时隔离]
    B --> C[固定LLM抽取业务JSON]
    C --> D[Schema与原文证据校验]
    D --> E[程序聚合31列特征]
    S[有来源与有效时间的系统档案] --> E
    E --> F[开发CatBoost]
    E --> G[测试CatBoost]
    F --> O[双档位 / 概率 / 分析报告]
    G --> O
    D --> O
    B -. 当前样例的规则后端 .-> D
    E -. 分类器未训练 .-> H[正式预测null / 单独规则演示]
```

31列由当前版本预先定义：24列需求特征＋7列系统档案特征。聚合函数按明细计数、读取状态并关联系统档案，不生成任意难度分数。

| 银行样例中的内容 | 生成的特征 |
| --- | --- |
| 2项业务逻辑变更、1项界面变更 | business_logic_change_count=2、ui_change_count=1 |
| 6条明确规则、4个不同产品ID | business_rule_count=6、products_count=4 |
| 1条“个贷→数仓→FTP”业务路径 | data_paths_count_observed=1；不能由此推断接口数 |
| 接口数未说明 | technical_interface_count=null，known=0，state=unknown |
| 存在原文冲突 | has_conflict=1 |
| 未提供审核后的系统档案 | 系统驱动保持unknown |

学习层把未知接口数转换为-1并保留缺失标记；CatBoost按类别特征处理字符串。聚合规则见[features.py](src/effort_predictor/features.py)，全部列定义见[特征字典](docs/特征字典.md)。

## 3. 本地运行案例

要求Python3.11/3.12；当前本机已验证Python3.11.3。项目根目录执行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_local.ps1
.\.venv\Scripts\python.exe -X utf8 run.py doctor --check-imports
.\.venv\Scripts\python.exe -X utf8 run.py demo --output outputs/readme_example
```

输入为[银行脱敏需求Word](需求文档模型/银行业务需求说明书_姓名脱敏版.docx)。当前提取5项业务变更、6条规则、4个产品和1条业务路径；物理接口数仍未知。历史预计工时在提取前隔离，不能充当预测答案。

实际结果：[分析报告](outputs/readme_example/report.md) · [业务JSON](outputs/readme_example/requirement.json) · [完整31列输入](outputs/readme_example/classifier_input.json) · [预测JSON](outputs/readme_example/prediction.json)。

默认档位按1人天=8人时：ZERO=0、XS=(0,1]、S=(1,3]、M=(3,5]、L=(5,10]、XL>10人天。概率尚未校准，档位范围不是置信区间。

## 4. 整个数据集的训练与测试

```mermaid
flowchart TB
    A[来源审核 / 去重 / 需求家族登记] --> B[人工审核业务JSON]
    B --> C[家族隔离划分抽取训练/验证/测试集]
    C --> D[基座验证 / 可选QLoRA]
    D --> E[验证集选型并冻结抽取器]
    E --> ET[独立抽取test评价]
    E --> F[prepare批量生成需求级特征]
    A --> L[独立开发/测试工时标签]
    L --> F
    F --> G[按时间与家族划分train/validation/test]
    G --> H[train拟合双CatBoost]
    G --> I[validation早停与基线对照]
    G --> Q[跨界家族或晚获得标签隔离]
    H --> J[冻结组合模型]
    I --> J
    J --> K[独立test最终评价与部署回放]
```

- LLM监督目标是“文档→人工审核业务JSON”；分类器监督目标是“31列特征→开发/测试档位”。
- 工时来自可信历史记录或统一口径专家审核；预计/实际分开，缺失角色标签不填0。
- test不参与拟合或选参；组合模型最终test也应排除用于LLM微调的需求家族，需统筹审核两个阶段的划分。
- 当前已导入18份PURE候选，尚无核验双角色工时标签。公开候选不等于已审核训练集；单份银行样例不足以训练或证明泛化能力。

批量命令、标签模板、QLoRA与远程推断步骤见[完整训练与推断手册](docs/需求基础模型完整训练与推断手册.md)。

## 5. 评价指标

| 层次 | 主要指标 | 用途 |
| --- | --- | --- |
| 抽取可用性 | JSON/契约通过率 | 判断输出是否可进入后续处理 |
| 抽取内容 | 规则/变更集合Micro-P/R/F1、事实状态和值准确率 | 检查遗漏、误增和状态；集合匹配是代理指标，仍需人工语义审核 |
| 证据与未知项 | 证据ID存在率、unknown/conflict识别 | 区分有据事实、未知与冲突 |
| 双角色分类 | Macro-F1、每档召回、混淆矩阵 | 开发/测试分别报告；Macro-F1按真实或预测出现的类别计算，同时报告类别覆盖 |
| 有序误差 | 平均绝对档位距离、相差不超过一档准确率 | 区分小错档与大错档，不是人时回归误差 |
| 低估与概率 | 低估两档及以上比例、Brier、logloss | 检查严重低估及概率质量；不代表已完成概率校准 |
| 泛化与对照 | 按系统分组、众数和文本TF-IDF逻辑回归基线 | 检查结构化模型增益与系统差异 |

## 6. 文档与目录

- [详细输入输出、聚合示例与训练测试说明](docs/README_输入输出与训练测试.md)
- [完整训练与推断手册](docs/需求基础模型完整训练与推断手册.md)
- [行业规则与证据](docs/行业需求分析规则与证据.md)
- [200元租卡执行单](docs/200元租卡执行单.md)

```text
src/effort_predictor/       解析、抽取、特征、训练、评价与API
configs/ schemas/ prompts/ 参数、业务契约与提示词
scripts/ deploy/           本地运行、数据导入、QLoRA与AutoDL迁移
需求文档模型/              原有设计材料与脱敏案例
data/                      文档台账、独立标签、系统档案及数据分区
models/                    基座、适配器与分类器权重位置
outputs/readme_example/    小体积的实际案例输出
tests/                     工程行为与模型生命周期检查
```

Git保留代码、配置、文档、脱敏案例及小体积示例；`.venv`、模型权重/下载碎片、安装缓存、外网原件和其他生成结果按`.gitignore`留在本地。完整项目目录较大不代表代码本身较大。
