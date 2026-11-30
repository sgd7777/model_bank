"""Generate the editable SVG architecture, using no downloaded image assets."""
from html import escape
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
parts=['''<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1260" viewBox="0 0 1440 1260">
<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#527086"/></marker></defs>
<style>text{font-family:'Microsoft YaHei','Noto Sans CJK SC',sans-serif;fill:#173448} .title{font-size:32px;font-weight:700}.section{font-size:22px;font-weight:700}.name{font-size:20px;font-weight:700}.body{font-size:17px}.small{font-size:16px;fill:#496475}.line{fill:none;stroke:#527086;stroke-width:2;marker-end:url(#arrow)}.dash{stroke-dasharray:7 5}</style>
<rect width="1440" height="1260" fill="#f5f8fb"/>
<text x="50" y="60" class="title">需求基础模型：需求理解 × 双角色工作量分级</text>
<text x="50" y="94" class="body">v0.3 · 文档分析服务 · 固定证据与版本 · Qwen / LoRA 抽取 + 开发 / 测试 CatBoost</text>''']

def rect(x,y,w,h,fill='#fff',stroke='#c9d7e1',radius=12):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}"/>')

def txt(x,y,text,cls='body'):
    parts.append(f'<text x="{x}" y="{y}" class="{cls}">{escape(text)}</text>')

def card(x,y,w,title,lines,h=112,color='#fff'):
    rect(x,y,w,h,color)
    txt(x+18,y+31,title,'name')
    for i,line in enumerate(lines):txt(x+18,y+59+i*25,line,'body')

def arrow(points,dash=False):
    parts.append(f'<path d="{points}" class="line'+(' dash' if dash else '')+'"/>')

rect(40,122,1360,144,'#eaf1f7')
txt(60,153,'01  来源与准入','section')
card(60,170,630,'来源文档：DOCX / 文本 PDF / TXT / MD / PURE XML',
     ['当前：自有银行样例 + 18 份 PURE 候选 + 银行公开说明书'],h=77)
card(715,170,665,'来源、使用许可、需求族、版本及估算时点',
     ['候选 ≠ 已审核训练集；未知开发 / 测试标签保持空值'],h=77)

rect(40,285,1360,535,'#fff')
arrow('M60 208 H25 V400 H60')
txt(60,316,'02  在线分析：本地命令行 / POST /v1/analyze','section')
xs=[60,334,608,882,1156]
cards=[('解析与定位',['正文 / 表格 / 实际页码','缺图、扫描件标记复核']),
       ('标签与人员栏目隔离',['历史预计 / 实际工时移除','文档内指令作为数据']),
       ('Qwen3-8B 抽取',['冻结基座，LoRA 可选','业务变更 / 规则 / 数据流']),
       ('结构与证据校验',['Schema + 原文块引用','未知 / 排除 / 冲突保留']),
       ('固定 31 列特征',['程序聚合，不由 LLM 打分','15 数值 + 16 类别'])]
for x,(title,lines) in zip(xs,cards):card(x,345,224,title,lines,color='#f4f8fc')
for x in xs[:-1]:arrow(f'M{x+224} 400 H{x+274}')
card(334,548,498,'经审核的系统档案（有效时间受控）',
     ['架构 / 耦合 / 发布约束 / 测试环境 / 自动回归',
      '保留来源与版本；缺失为 unknown，不套系统倍数'],h=123,color='#eaf5f2')
arrow('M832 602 H855 V503 H1268 V457')
txt(910,493,'系统上下文','small')
card(882,548,224,'开发分类器',['CatBoost · 需求级','独立开发标签'],h=112,color='#eaf0fe')
card(1156,548,224,'测试分类器',['CatBoost · 需求级','独立测试标签'],h=112,color='#eaf0fe')
arrow('M1268 457 V520 H994 V548');arrow('M1268 520 V548')
card(60,548,244,'未训练的演示旁路',['限定案例规则提取','人工系数 → 演示档位','正式预测 = null'],h=123,color='#fff5df')
card(882,711,498,'分析报告 / JSON / 原文证据 / 复核事项',
     ['有模型：双档位＋未校准概率；缺模型：明确未训练'],h=86,color='#eaf5f2')
arrow('M994 660 V690 H1131 V711');arrow('M1268 660 V690 H1131')
arrow('M182 671 V754 H882',True)
txt(60,795,'模型失败返回错误；不以规则输出冒充已运行的 LLM。证据校验不能代替人工语义复核。','small')

rect(40,844,1360,290,'#eaf1f7')
txt(60,879,'03  离线训练与留出评价：两类监督，分开训练，组合交付','section')
card(60,903,630,'A · LLM 抽取层（GPU）',
     ['人工审核文档块 → 业务 JSON → QLoRA → 固定适配器',
      '仅训练 completion；基座冻结；不学习工时答案',
      '评价：结构通过率 / 证据引用 / 规则与事实 / unknown'],h=151)
card(715,903,665,'B · 工作量分级层（CPU）',
     ['时间 + 需求族隔离 → 双角色标签 → 两个 CatBoost',
      '对照：众数 / 文本 TF-IDF；分别处理角色缺失标签',
      '评价：Macro-F1 / 错档距离 / 严重低估 / 系统分组'],h=151)
txt(60,1094,'部署版本包：基座 commit + adapter SHA + 提示词 / Schema + 系统档案快照 + 特征版本 + 两个分类器','body')
txt(60,1175,'当前边界：已验证本地工程流程；完整 8B 权重、GPU LoRA 与真实业务准确率尚未验证。','name')
txt(60,1211,'虚线为演示旁路；绿色为可追溯上下文 / 输出；蓝色为学习模块。公开资料不自动具备双角色工时标签。','small')
parts.append('</svg>')
target=ROOT/'docs/images/需求基础模型架构.svg';target.parent.mkdir(parents=True,exist_ok=True)
target.write_text('\n'.join(parts),encoding='utf-8');print(target)
