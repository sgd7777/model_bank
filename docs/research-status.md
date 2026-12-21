# 需求特征研究与部署进展

| 环节 | 状态 |
| --- | --- |
| AutoDL | Ubuntu 22.04.5、Python 3.12.3、PyTorch 2.8.0+cu128、RTX 6000D，显存总量 85,651 MiB |
| 目录 | 项目 `/root/autodl-tmp/model_to_gzb`，权重 `/root/autodl-tmp/model_weights`，数据盘 150 GB |
| 项目环境 | `.venv-autodl/bin/python`，离线安装及 `pip check` 通过 |
| Qwen3 | Qwen3-30B-A3B 完整 BF16，16 个权重分片。公开资料冒烟峰值约 56.9 GiB 已分配显存 |
| BGE-M3 和重排 | 公开资料冒烟返回 1024 维向量、有效重排分数 |
| 本地数据 | 六份真实脱敏需求与人天标签，统一按请求编号匹配 |
| 个贷 RAG | 83 份候选资料中入库 10 份，形成 350 个片段 |
| 正式精度 | 个贷抽取、NESMA 候选及分类分数等待金标与真实人天数据复核 |

AutoDL 已用公开资料完成一轮三模型调用、混合检索与结构化输出检查。对一个公开变更请求片段的五种子试验全部通过引用校验，工作项计数均为 1，标准差为 0，集合平均 Jaccard 为 1。模型给出的 EI 仍是候选，需按业务边界复核。[公开变更请求](https://github.com/python/cpython/issues/163106)

本地最新一轮在六份文档上解析了 29 个功能分片，16 个进入个贷 BM25 检索。发现命中原有五级分类调整菜单和跨机构移交审批菜单，也发现文件交换主题被误召回到客户检索资料。源码、入库清单、案例判法和评估设计见[模型方法](model-method.md)。

## 抽取与 NESMA

使用功能小节进行检索。个贷正文优先用同系统的菜单、流程、接口和逻辑数据说明辅助辨认对象与系统边界。明确属于其他系统的小节使用通用提示。跨系统需求保留负责改造的系统和交互对端。所有工作项都须引用当前原文的块号与逐字片段。

技术维度包括界面、查询、规则、状态、审批、报表、导出、数据、批量迁移、通知和系统联动。只有可定位的物理表改造才计入观察值。精确的表新建、读写数量及接口变更数量需要设计清单。当前没有观察到候选时，抽取计数为零，实际设计规模待复核。

LLM 标出 ILF、EIF、EI、EO、EQ 候选及依据，程序先合并同组证据，将冲突和不明边界挂起复核，再用 Estimated FPA 默认权重计算 `7×ILF + 5×EIF + 4×EI + 5×EO + 4×EQ`。当前分数用于对照，增强功能点计数需要复核应用边界、基本过程和具体增改删规则。[NESMA 早期功能点分析](https://nesma.org/wp-content/uploads/2015/11/Early-Function-Point-Analysis-vs-2015-07-15-EN.pdf#page=3)

## 实验与指标

| 实验 | 度量 |
| --- | --- |
| 同一批文档比较 plain、prior、rag，固定模型和采样设置 | 有效输出率、工作项与系统集合 Precision、Recall、F1、证据定位匹配、NESMA 候选集合 F1、计数 MAE |
| 评估同系统召回与重排 | Recall@k、Hit@k、MRR@k，相关片段由人工复核 |
| 评估随机性 | 默认温度 0、种子 42。任选温度 0.2 的五种子实验，种子 11、23、42、71、101。严格多数归并工作项，数值报告均值、标准差和范围，工作项报告两两 Jaccard |
| 评估新增维度的价值 | 固定需求家族划分，比较技术特征、加 NESMA、加 RAG 的开发和测试 Macro F1，并看分类别 Precision、Recall、F1、样本数及混淆矩阵 |

种子减少同一环境的随机波动。模型、依赖、硬件和索引版本也需要记录。分类档位采用类别统计。[PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## 数据入口

`data/documents/<request_id>.docx` 和 `data/labels.csv` 即文档和标签，标签列为 `request_id,development_days,testing_days`。缺项留空。训练时另用 `data/partitions.csv`，列为 `request_id,family_id,split,label_kind,scope_version,label_quality`。同家族与重复正文隔离，按统一标签口径复核。系统继续沿用已有的六档人天边界。

`score-extraction` 读取实验与金标 JSONL。金标含 `request_id`、`review_status=verified`、`items`，可附已标注计数 `features`。工作项字段与 LLM 输出一致。精确匹配前由人工归一对象词，失败或缺失输出按遗漏计入分母。`score-retrieval` 读取含 `review_status=verified`、`relevant`、`retrieved` 的 JSONL。

有足够复核后再评估微调。LLaMA-Factory 所需数据为需求正文块到证据 JSON，按需求家族分割。开发和测试人天标签服务于最终两棵决策树。
