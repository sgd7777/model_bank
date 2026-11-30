# 需求基础模型 v0.3

当前入口：[完整训练与推断手册](docs/需求基础模型完整训练与推断手册.md)、[架构图](docs/images/需求基础模型架构.png)、[200元租卡计划](docs/租卡与一周实验计划.md)、[行业规则](docs/行业需求分析规则与证据.md)。

实例尚未创建，先按[200元租卡执行单](docs/200元租卡执行单.md)准备。`scripts/plan_gpu_budget.py`可按实际报价计算可用小时和超预算情况，不购买实例或操作账号资金。

v0.3已接通文档上传分析API、SFT/QLoRA训练与抽取评测、双CatBoost生命周期、时间受控系统档案、31列特征和公开候选数据导入。项目`.venv`已补齐scikit-learn、CatBoost及间接依赖。实际检查见`outputs/test_results_v03_final.txt`，不代表业务准确率。

```powershell
.\.venv\Scripts\python.exe -X utf8 run.py doctor --check-imports
.\.venv\Scripts\python.exe -X utf8 run.py demo
.\.venv\Scripts\python.exe -X utf8 run.py serve --extractor rules --port 8000
```

LLM基座与两个工时分类器是不同训练层。先在AutoDL直接下载固定Qwen基座，测试抽取效果；有审核JSON后才做可选QLoRA，有可信开发/测试标签后才训练分类器。公开候选18份目前无已核验双角色工时，完整8B推断/GPU训练尚未验证；正式预测继续明确未训练。模型下载、训练、推断、服务、文件分类和迁移命令以新版手册为准。

![当前架构](docs/images/需求基础模型架构.png)

---

以下为v0.2及首版的历史说明，包含旧特征列数和旧安装状态；保留作设计演进参考，不作为当前状态。

# 需求文档工作量分级预测本地项目（历史）

当前版本 **0.2**：修复PyCharm隔离环境缺少scikit-learn的问题，增加本地8B量化推理、HF/PEFT适配器推理和AutoDL迁移工具。下面的正式分类器仍需历史标签训练；基础LLM是否已经运行，请看具体报告的提取后端，不要把两种训练混为一谈。

## 本次新增入口

始终使用PyCharm当前项目的解释器；全局Python的包不会自动出现在`.venv`中：

```powershell
.\.venv\Scripts\python.exe -X utf8 run.py doctor --check-imports
.\.venv\Scripts\python.exe -X utf8 run.py demo
.\.venv\Scripts\python.exe -X utf8 run.py deployment-status
```

8B完整权重校验完成后，使用本机量化模型：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_local_llm.ps1
.\.venv\Scripts\python.exe -X utf8 run.py llm-smoke
.\.venv\Scripts\python.exe -X utf8 run.py demo --extractor openai-local --config configs/local_llm.json --output outputs/llm_demo
```

`deployment-status`显示真实的下载/校验/服务状态；**下载中不代表模型已成功部署**。Qwen3-8B Q4_K_M约5.03GB，需要完整下载并通过官方SHA256校验，才会激活为可加载的`.gguf`文件。下载状态由`outputs/deployment/download_status.json`持续更新；它没有上传需求材料。中断后可运行：

```powershell
python -X utf8 -u scripts/download_local_assets.py --model-only --modelscope --workers 48
```

本机GTX1060 6GB和约8GB内存使用独立的llama.cpp Vulkan服务，不要求安装CUDA版Python torch；AutoDL改用CUDA PyTorch和原始HF权重，不搬Windows虚拟环境。

- [AutoDL部署与LoRA路线](docs/AutoDL部署与LoRA路线.md)：先测基座、何时微调、如何导出并部署适配器。
- [本地环境修复记录](docs/本地环境修复记录.md)：sklearn根因与当前解释器；准确安装结果见`outputs/dependency_repair_report.json`。
- [本地模型下载及运行说明](docs/模型下载清单.md)：来源、哈希与服务命令。

PyCharm的Run菜单新增Demo、Local_LLM_Smoke、Local_LLM_Requirement三个运行配置。首次恢复环境可用`scripts/setup_local.ps1`；无论是否激活终端，都可直接使用上面的`.venv`解释器。

## 首版基础设计

本项目把既有需求 DOCX 转为有原文证据的业务结构和固定特征，预留开发、测试两个独立分类模型。首版已经能处理文件夹中的脱敏需求案例，兼容本机 Windows 和 Python 3.11.3。

**当前没有训练开发/测试工作量分类器。** 默认使用限定业务范围的规则提取器和人工参数，展示一个可以运行、检查和替换的完整流程。正式模型字段保持 `not_trained / null`，规则演示单独保存，不输出虚构概率。

## 先运行

在 PowerShell 中执行：

```powershell
Set-Location D:\model_bank
python -X utf8 run.py demo
```

项目环境需安装requirements.txt；安装和实际导入结果以环境修复记录为准。也可以运行 `powershell -ExecutionPolicy Bypass -File .\scripts\run_demo.ps1`，该脚本仅调用本地Python。

默认输出：

- `outputs/demo/report.md`：便于阅读的需求分析和演示结果。
- `outputs/demo/prediction.json`：正式模型状态及单独的规则演示档位。
- `outputs/demo/requirement.json`：业务变更、规则、产品、路径、未知项与冲突。
- `outputs/demo/features.json`：固定的 24 列模型输入。
- `outputs/demo/evidence.json`：原文逐字证据及DOCX块/表格行列位置。
- `outputs/demo/parsed_document.json`：已隔离标签和人员栏目后的解析结果。
- `outputs/demo/redaction_audit.json`：隔离的位置和原因，不存储工时答案。
- `outputs/demo/run_manifest.json`：来源哈希、运行时点、配置及流程版本。

本案例规则演示为开发 **M（3,5] 人天**、测试 **S（1,3] 人天**。这些是人工系数生成的演示档位，不能用于证明模型准确率或直接承诺排期。原文自带的3和1.5人天被独立存入标签参考文件；默认预测流程不读取该文件。

## 先看哪些设计

1. [需求分析与模型设计](docs/需求分析与模型设计.md)：目的、方案取舍、模型输入输出和实现边界。
2. [数据规范与训练流程](docs/数据规范与训练流程.md)：样本、标签、分区、后续训练命令。
3. [模型下载清单](docs/模型下载清单.md)：哪些以后需要权重、哪些只是Python依赖。
4. [特征字典](docs/特征字典.md)：24列输入的含义、顺序与缺失处理。
5. [验证记录](docs/验证记录.md)：本机环境、已验证部分和未验证部分。

## 目录

```text
model_bank/
  需求文档模型/                    原有方案和原始需求，保持原件
  src/effort_predictor/             解析、隔离、提取、聚合、分类、训练和命令行
  configs/default.json             档位、演示系数、训练超参数、本地LLM配置
  schemas/requirement_v1.schema.json 结构化输出契约
  prompts/extract_v1.txt            固定LLM提取提示词
  data/raw/                        新增原始需求快照
  data/manifests/                   文档台账与空模板
  data/labels/                      独立历史标签与空模板
  data/extraction_annotations/      未来人工审核的结构化抽取标注
  data/interim/                     未来批量解析缓存
  data/processed/                   批量需求级特征
  data/splits/train/                训练集
  data/splits/validation/           验证集
  data/splits/test/                 最终测试集
  data/splits/quarantine/           无法安全分区的样本
  models/pretrained/               以后手动放置Qwen等固定版本权重
  models/trained/                  以后保存开发/测试分类器与版本包
  outputs/demo/                    当前真实需求的小案例结果
  outputs/runs/                    新文档每次预测的结果
  logs/                            预留服务日志目录，当前CLI不产生独立服务日志
  tests/                           行为、数据泄漏和模型生命周期测试
  scripts/run_demo.ps1              一键运行案例
  run.py                           无需安装项目的入口
```

## 常用命令

```powershell
python -X utf8 run.py doctor --probe-cuda
python -X utf8 run.py predict --document "D:\你的目录\需求.docx" --requirement-id REQ-002
python -X utf8 -m unittest discover -s tests -v
```

`predict` 默认也使用规则提取器；对未覆盖的业务会输出“信息不足”，不会套用FTP案例的功能清单。接入通用需求理解需要准备本地LLM，详见下载清单。旧版 `.doc`、PDF、OCR、RAG和Embedding尚未接入；已支持加载现成PEFT LoRA适配器，但没有用本项目数据执行LoRA训练。

如需虚拟环境，可先使用现有包启动一个项目环境；当前没有自动创建或改变您的全局Python环境：

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -X utf8 run.py demo
```

`--system-site-packages` 会继承本机已安装依赖，方便当前离线验证。以后在独立环境安装 `requirements*.txt` 以获得隔离的部署环境。本项目支持直接源码运行和可选的 `python -m pip install --no-deps --no-build-isolation -e .` 编辑安装；暂未打包独立分发的wheel资产。
