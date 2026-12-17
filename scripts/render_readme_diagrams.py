"""Render repository-native flowcharts to PNG/SVG; GitHub needs no Mermaid renderer."""
from html import escape
import math
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'pipeline/docs/images'


class Diagram:
    def __init__(self,width,height,title,subtitle,*,output=None):
        self.output = output or OUT
        self.width,self.height,self.scale=width,height,2
        self.image=Image.new('RGB',(width*2,height*2),'#f6f8fc')
        self.draw=ImageDraw.Draw(self.image)
        self.font_path=next((p for p in (os.environ.get('DIAGRAM_FONT',''),
            'C:/Windows/Fonts/msyh.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc') if p and Path(p).is_file()),None)
        if not self.font_path:raise ValueError('Set DIAGRAM_FONT to a Chinese TrueType/OpenType font.')
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                  '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#526a80"/></marker></defs>',
                  f'<rect width="{width}" height="{height}" fill="#f6f8fc"/>']
        self.text(48,30,title,36)
        self.text(48,88,subtitle,22,'#546a80')

    def font(self,size):return ImageFont.truetype(self.font_path,size*self.scale)

    def text(self,x,y,text,size=22,color='#173448'):
        self.draw.text((x*2,y*2),text,font=self.font(size),fill=color,anchor='lt')
        self.svg.append(f'<text x="{x}" y="{y+size}" font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif" font-size="{size}" fill="{color}">{escape(text)}</text>')

    def rectangle(self,x,y,w,h,fill='#ffffff',stroke='#cedae7'):
        self.draw.rounded_rectangle((x*2,y*2,(x+w)*2,(y+h)*2),radius=20,fill=fill,outline=stroke,width=2)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}"/>')

    def node(self,x,y,w,h,title,lines,fill='#ffffff'):
        self.rectangle(x,y,w,h,fill)
        self.text(x+18,y+16,title,26)
        yy=y+58
        for line in lines:
            current=''
            for char in line:
                if self.draw.textlength(current+char,font=self.font(21))>2*(w-36):
                    self.text(x+18,yy,current,21);yy+=29;current=''
                current+=char
            self.text(x+18,yy,current,21);yy+=29
        if yy>y+h+6:raise ValueError('Flowchart text overflows: '+title)

    def arrow(self,points,dashed=False):
        pts=[(int(x*2),int(y*2)) for x,y in points]
        for start,end in zip(pts,pts[1:]):
            if not dashed:self.draw.line((start,end),fill='#526a80',width=4)
            else:
                length=math.dist(start,end)
                for pos in range(0,int(length),22):
                    a=pos/length;b=min(pos+13,length)/length
                    self.draw.line(((start[0]+(end[0]-start[0])*a,start[1]+(end[1]-start[1])*a),
                                    (start[0]+(end[0]-start[0])*b,start[1]+(end[1]-start[1])*b)),fill='#526a80',width=4)
        a,b=pts[-2:];angle=math.atan2(b[1]-a[1],b[0]-a[0]);length=24;spread=.45
        self.draw.polygon([b,(b[0]-length*math.cos(angle-spread),b[1]-length*math.sin(angle-spread)),
                           (b[0]-length*math.cos(angle+spread),b[1]-length*math.sin(angle+spread))],fill='#526a80')
        self.svg.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in points)+'" fill="none" stroke="#526a80" stroke-width="2" marker-end="url(#arrow)"'+(' stroke-dasharray="7 5"' if dashed else '')+'/>')

    def save(self,name):
        self.output.mkdir(parents=True,exist_ok=True)
        self.image.save(self.output/(name+'.png'),optimize=True)
        (self.output/(name+'.svg')).write_text('\n'.join(self.svg+['</svg>']),encoding='utf-8')


def pipeline():
    d=Diagram(1440,1010,'需求基础模型的文档分析流程','每份需求独立处理：业务JSON → 固定31列 → 开发 / 测试双角色结果')
    for x in (50,395,740):d.arrow([(x+305,210),(x+345,210)])
    d.arrow([(1237,275),(1237,330),(1200,330),(1200,365)])
    d.arrow([(860,440),(1010,440)])
    d.arrow([(1200,515),(1200,550),(835,550),(835,580)])
    d.arrow([(1200,550),(1237,550),(1237,580)])
    d.arrow([(835,710),(835,755),(1035,755),(1035,790)])
    d.arrow([(1237,710),(1237,755),(1035,755)])
    d.arrow([(1010,440),(980,440),(980,540),(320,540),(320,580)],True)
    d.arrow([(320,730),(320,850),(685,850)],True)
    d.arrow([(547,275),(547,315),(1237,315),(1237,275)],True)
    d.node(50,145,305,130,'1 需求数据集',['文档台账：N份需求','DOCX / 文本PDF / 文本'])
    d.node(395,145,305,130,'2 解析与隔离',['文本块与来源定位','隔离历史工时和人员栏'])
    d.node(740,145,305,130,'3 固定LLM抽取',['Qwen3-8B / 可选LoRA','变更、规则、路径、事实'])
    d.node(1085,145,305,130,'4 结构与证据校验',['JSON Schema与原文引用','保留未知、冲突与缺失'])
    d.text(690,286,'当前案例可使用规则后端',19)
    d.node(390,365,470,150,'有审核依据的系统档案',['按系统ID与估算时点关联','架构、耦合、发布、测试环境等','未提供的资料保持unknown'],'#eaf6f1')
    d.node(1010,365,380,150,'5 固定31列特征',['程序聚合：24列需求＋7列档案','15列数值＋16列类别','所有分区共用相同列与映射'],'#eaf0ff')
    d.node(685,580,300,130,'开发CatBoost',['独立开发工时标签','输出开发档位与概率'],'#eaf0ff')
    d.node(1085,580,305,130,'测试CatBoost',['独立测试工时标签','输出测试档位与概率'],'#eaf0ff')
    d.node(50,580,540,150,'分类器尚未训练时',['正式开发 / 测试预测为null','人工规则演示单独标记','不产生伪造的模型概率'],'#fff4dd')
    d.node(685,790,705,135,'需求分析报告与JSON',['业务结构、证据、特征、双角色结果和复核事项','概率目前未校准；档位范围不是置信区间'],'#eaf6f1')
    d.text(50,960,'实线：目标推断流程；虚线：规则后端或未训练旁路。当前案例实际使用规则后端。',21)
    d.save('requirement_pipeline')


def training():
    d=Diagram(1440,1270,'需求基础模型的训练与测试流程','两类监督分别训练；独立测试集不参与拟合、早停或选参')
    d.rectangle(40,260,640,870,'#edf3fa');d.rectangle(760,260,640,870,'#edf5f1')
    d.arrow([(720,220),(720,250),(370,250),(370,300)])
    d.arrow([(720,250),(1070,250),(1070,300)])
    for x in (370,1070):
        for y in (410,580,750,920):d.arrow([(x,y),(x,y+60)])
    d.arrow([(650,865),(720,865),(720,525),(790,525)])
    d.node(350,130,740,90,'审核后的多份需求与元数据',['来源、文档版本、需求ID、家族ID与去重记录'])
    d.node(70,300,580,110,'A1 人工审核业务JSON',['功能、规则、状态与原文证据；不含工时答案'])
    d.node(70,470,580,110,'A2 固定抽取数据划分',['相同需求 / 版本 / 家族不得跨训练、验证、测试'])
    d.node(70,640,580,110,'A3 基座验证与可选QLoRA',['训练集拟合；验证loss选检查点；只训练适配器'])
    d.node(70,810,580,110,'A4 验证选型后冻结抽取版本',['基座commit、适配器、提示词与Schema一起固定'])
    d.node(70,980,580,110,'A5 独立抽取test评价',['JSON、规则、事实、证据和unknown；人工语义复核'])
    d.node(790,300,580,110,'B1 独立开发与测试工时标签',['预计 / 实际分开；统一活动范围，缺失不填0'])
    d.node(790,470,580,110,'B2 prepare批量生成31列特征',['复用冻结抽取器与审核系统档案，一份需求一行'])
    d.node(790,640,580,110,'B3 按时间与家族划分',['train早于validation和test；跨界家族与晚标签隔离'])
    d.node(790,810,580,110,'B4 CPU训练两个CatBoost',['train拟合，validation早停 / 选参并对照简单基线'])
    d.node(790,980,580,110,'B5 冻结后独立test与部署回放',['分角色 / 分系统报告，保存模型与系统档案快照'])
    d.text(60,1162,'组合模型的最终test需求家族，也不得用于上游LLM适配器训练。',23)
    d.text(60,1205,'当前审核数据条件不足时，代码明确阻止正式训练；单份案例只验证流程。',22)
    d.save('training_workflow')


if __name__=='__main__':
    pipeline();training();print('Rendered two README diagrams as PNG and editable SVG.')
