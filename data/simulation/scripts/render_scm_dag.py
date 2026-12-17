"""Render the grouped causal graph used by the synthetic workload experiment."""
from pathlib import Path
import sys


SECTION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SECTION.parent.parent / 'scripts'))

import render_readme_diagrams as diagrams


def main():
    diagram = diagrams.Diagram(1440, 931, '静态 SCM 的需求工时生成图',
                               '一次 DAG 抽样生成一份需求，输出一行特征及开发、测试两个标签',
                               output=SECTION / 'docs/images')

    diagram.arrow([(220, 242), (220, 300)])
    diagram.arrow([(610, 242), (610, 273), (1040, 273), (1040, 300)])
    diagram.arrow([(610, 242), (610, 273), (320, 273), (320, 300)])
    diagram.arrow([(1270, 242), (1270, 263), (1415, 263), (1415, 585), (1392, 585)])
    diagram.arrow([(200, 440), (200, 528)])
    diagram.arrow([(390, 440), (390, 480), (745, 480), (745, 528)])
    diagram.arrow([(960, 440), (960, 460), (380, 460), (380, 528)])
    diagram.arrow([(1060, 440), (1060, 505), (880, 505), (880, 528)])
    diagram.arrow([(555, 440), (555, 487), (1140, 487), (1140, 528)])
    diagram.arrow([(1170, 440), (1170, 459), (1210, 459), (1210, 528)])
    diagram.arrow([(200, 640), (200, 690), (390, 690), (390, 730)])
    diagram.arrow([(745, 640), (745, 690), (570, 690), (570, 730)])
    diagram.arrow([(1210, 640), (1210, 730)])

    diagram.node(48, 137, 344, 105, '需求类型和潜在规模', ['逻辑、界面、报表、集成等'])
    diagram.node(433, 137, 510, 105, '系统场景', ['架构、耦合、发布、复用、测试环境等'])
    diagram.node(988, 137, 404, 105, '文档覆盖和观测噪声', ['影响这份需求可见的信息'])
    diagram.node(48, 300, 552, 140, '潜在变更范围', ['规则、界面、报表、产品、数据路径', '接口、权限、业务状态变更'])
    diagram.node(778, 300, 614, 140, '潜在实施与测试条件', ['耦合、遗留改造、复用、发布协调', '测试环境和回归自动化'])
    diagram.node(48, 528, 396, 112, '开发工时', ['构建和联调负担＋任务扰动'], '#edf2ff')
    diagram.node(486, 528, 439, 112, '测试工时', ['设计和执行负担＋任务扰动'], '#edf2ff')
    diagram.node(988, 528, 404, 112, '文档与档案中的可见值', ['状态、缺失、冲突及档案驱动'], '#eaf6f1')
    diagram.node(168, 730, 615, 112, '分别按既定边界转为开发与测试档位', ['两组监督标签用于训练或测试'], '#edf2ff')
    diagram.node(988, 730, 404, 112, '聚合为一行 29 列', ['分类器只读可见特征'], '#eaf6f1')
    diagram.text(48, 877, '每条需求重新抽取噪声。开发与测试共享任务扰动，各自另有独立噪声。', 21)
    diagram.save('static_scm_dag')


if __name__ == '__main__':
    main()
