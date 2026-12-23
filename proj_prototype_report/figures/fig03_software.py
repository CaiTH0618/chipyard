"""Compilation, allocation and execution of the same subgraph variants."""
from common import start, box, label, arrow, line, export, BLUE, GREEN, GOLD, INK, parts

device_top = 1076
start(1500,device_top+359)
navy = '#234c71'
gray = '#f1f4f7'

def layer(y,h,title,host):
    box(10,y,1480,h,sw=3.4)
    label(750,y+38,title,33,True,'black')
    label(1455,y+38,host,24,anchor='end')

def item(x,y,w,h,s,fill='white',size=25,bold=False):
    box(x,y,w,h,fill,1.6)
    rows = s.splitlines()
    for index, row in enumerate(rows):
        row_y = y+h/2+(index-(len(rows)-1)/2)*size*1.2
        label(x+w/2,row_y,row,size,bold)

def title(x,y,s):
    label(x,y,s,28,True,navy)

def link(x,y,u,v,both=False):
    arrow(x,y,u,v,both,sw=3.4)

# The serving cuts enclose multiple compiler stages. Examples are independent.
layer(10,452,'离线模型编排程序','主机')
box(35,85,455,140,GOLD)
title(262,113,'调度子图划分')
# Each cut crosses a single edge between two independently scheduled segments.
for x,w,fill in [(47,130,BLUE),(189,146,GREEN),(347,131,BLUE)]:
    box(x,140,w,75,fill,0)
for x in (183,341):
    line(x,136,x,219,2,navy,'6 5')
nodes=[(65,178),(110,156),(110,200),(155,178),
       (213,178),(262,156),(262,200),(311,178),
       (369,178),(414,178),(459,178)]
for a,b in [(0,1),(0,2),(1,3),(2,3),(3,4),(4,5),(4,6),(5,7),(6,7),(7,8),(8,9),(9,10)]:
    x,y=nodes[a]
    u,v=nodes[b]
    arrow(x,y,u-10,v+(y-v)*10/(u-x),sw=2)
for x,y in nodes:
    parts.append(f'<circle cx="{x}" cy="{y}" r="9" fill="white" stroke="{navy}" stroke-width="2.5"/>')
link(262,225,262,267)
box(35,267,455,167,GOLD)
title(262,295,'算子融合')
item(51,321,423,44,'卷积-激活-池化',size=23)
item(51,376,423,44,'卷积-深度可分离卷积',size=23)
link(490,349,540,349)
box(540,85,340,349,GOLD)
title(710,118,'算子编排')
for index, keyword in enumerate([
    '计算阵列形状选择',
    '计算核心并行分块',
    '输入与权重数据复用',
    '输入与输出双缓冲',
    '共享存储数据管理',
]):
    item(555,151+53*index,310,44,keyword,size=24)

link(880,259,930,259)
box(930,85,535,349,GOLD)
title(1198,118,'算子的多版本程序实现')
# Each arrow connects the exposed edges of a matching pair of cards.
for offset in (2,1,0):
    top = 231-33*offset
    box(946+12*offset,top,168,177,BLUE,1.8)
    box(1203+12*offset,top,226,177,GREEN,1.8)
    y = top+24
    link(1114+12*offset,y,1203+12*offset,y)
label(1030,263,'资源配置',25,True)
item(955,290,150,43,'核心数量',size=23)
item(955,343,150,43,'共享存储容量',size=22)
label(1316,263,'算子程序',24,True)
item(1213,285,206,33,'计算核心指令',size=21)
item(1213,324,206,33,'共享 DMA 指令',size=21)
item(1213,363,206,33,'重定位表',size=21)
line(1316,408,1316,434,3.4)

layer(544,446,'在线调度系统程序','控制处理器')
link(1316,434,1316,627)
label(1302,502,'预装载模型程序与权重数据',25,True,anchor='end')
link(107,544,107,627)
link(381,627,381,544)
label(107,502,'请求与输入',25,True)
label(381,502,'返回结果',25,True)
# The policy picks a request; allocation and binding are separate decisions.
for x,w,name,actions in [
    (35,396,'请求级调度',['检查输入状态','选择就绪请求']),
    (508,467,'计算与存储资源分配',['选择空闲上下文与计算核心','分配共享存储容量与同步事件资源']),
    (1052,413,'选择程序版本',['按核心数与存储容量匹配','重定位地址与同步事件编号'])]:
    box(x,627,w,164,BLUE)
    title(x+w/2,657,name)
    for k,s in enumerate(actions):
        item(x+14,685+k*49,w-28,42,s,size=24)
link(431,712,508,712)
link(975,712,1052,712)
dispatch_top, dispatch_bottom = 839, 967
box(35,dispatch_top,940,dispatch_bottom-dispatch_top,gray)
title(505,864,'子图级调度')
for index, action in enumerate([
    '高优先级任务\n在当前子图结束后抢占',
    '多任务资源互补时\n并行执行',
    '同一模型的连续调度子图\n保留并复用中间数据',
]):
    item(49+308*index,888,296,65,action,size=23)
link(233,839,233,791)
label(260,814,'重新调度',22,anchor='start')
box(1052,dispatch_top,413,dispatch_bottom-dispatch_top,gray)
title(1258,879,'上下文执行控制')
label(1258,926,'提交程序、确认完成、释放资源',23)
link(1258,791,1258,839)
link(1052,921,975,921)

layer(device_top,349,'智能计算处理器程序','智能计算处理器')
link(1382,dispatch_bottom,1382,device_top)
label(1357,device_top-45,'管理命令',25,True,anchor='end')
link(1117,device_top,1117,dispatch_bottom)
label(1092,device_top-45,'执行状态',25,True,anchor='end')
# Per-core and shared programs expose separate instruction streams.
box(35,device_top+77,641,246,BLUE)
title(355,device_top+111,'计算核心程序')
for k,name in enumerate(('读引擎','矩阵计算单元','向量处理单元','写引擎')):
    x=48+155*k
    item(x,device_top+151,150,101,name+'\n指令序列',size=22,bold=True)
label(355,device_top+280,'在线选择可形变计算阵列形状',24)
label(355,device_top+307,'8×16、32×4、4×32 等',24)
box(733,device_top+77,331,246,GOLD)
title(898,device_top+111,'事件同步')
item(747,device_top+151,303,62,'计算核心内部的同步',size=22)
item(747,device_top+237,303,62,'计算核心之间、\n共享 DMA 之间的同步',size=21)
box(1121,device_top+77,344,246,GREEN)
title(1293,device_top+111,'共享 DMA 程序')
item(1135,device_top+151,316,62,'读引擎指令序列',size=23)
item(1135,device_top+237,316,62,'写引擎指令序列',size=23)
link(676,device_top+180,733,device_top+180,True)
link(1064,device_top+180,1121,device_top+180,True)
export('fig03_software')
