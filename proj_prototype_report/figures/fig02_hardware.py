"""Hardware hierarchy. The left panel expands core 0 of the cluster on the right."""
from common import start, box, label, arrow, line, export, BLUE, GREEN, GOLD, INK

start(1500,1160)
gray = '#f1f4f7'
navy = '#315d91'
def block(x,y,w,h,s,fill=gray,size=25,bold=False):
    box(x,y,w,h,fill,1.8)
    label(x+w/2,y+h/2,s,size,bold)

def data(x,y,u,v,both=True):
    arrow(x,y,u,v,both,sw=4)

def ctrl(x,y,u,v,both=False):
    arrow(x,y,u,v,both,control=True)

box(9,9,1482,1142,sw=5)
label(750,46,'智算芯片片上系统',34,True,'black')
block(34,82,402,68,'控制处理器',BLUE,28,True)
block(483,82,225,68,'中断管理')
debug_x, debug_width = 755, 225
block(debug_x,82,debug_width,68,'调试单元')
block(1027,82,438,68,'控制总线')
ctrl(436,116,483,116,True)
debug_center = debug_x + debug_width / 2
bus_entry = 1068
line(debug_center,150,debug_center,178,2.6,navy,'9 6')
line(235,150,235,178,2.6,navy,'9 6')
line(235,178,bus_entry,178,2.6,navy,'9 6')
ctrl(bus_entry,178,bus_entry,150)
box(33,205,1433,852,sw=3)
label(748,238,'智能计算处理器',33,True)
ctrl(1120,150,1120,270)
ctrl(1320,270,1320,150)
label(1105,238,'资源配置',24,color=navy,anchor='end')
label(1333,238,'执行状态',24,color=navy,anchor='start')

# Per-core instruction issue and independent execution streams.
box(54,270,826,763,'white',2.5,navy)
label(467,305,'计算核心',29,True)
box(75,340,784,110,GOLD)
label(467,368,'控制单元',27,True)
for x,s in [(92,'程序读取'),(365,'指令解码'),(638,'指令发射')]:
    block(x,394,204,43,s,'white',23)
    if x<638:
        ctrl(x+204,415,x+273,415)
# Independent DMA load and store issue ports.
box(75,512,242,205,BLUE)
label(196,542,'DMA',26,True)
for x,title in [(87,'读引擎'),(202,'写引擎')]:
    block(x,577,103,125,title,'white',24)
    ctrl(x+51,450,x+51,577)
for x,title,items in [
    (330,'矩阵单元',['输入缓存','可形变计算阵列','结果写回单元']),
    (601,'向量单元',['向量寄存器堆','向量运算单元','函数查找表'])]:
    box(x,512,258,205,BLUE)
    label(x+129,542,title,25,True)
    ctrl(x+129,450,x+129,512)
    for j,name in enumerate(items):
        block(x+13,574+j*46,232,38,name,'white',23)
# The event network and memory ports have distinct paths.
line(163,795,702,795,2.6,navy,'9 6')
block(277,765,271,60,'同步单元',GOLD,25,True)
for x in (163,260,702):
    ctrl(x,717,x,795,True)
ctrl(459,717,459,765,True)
for x in (113,228,566,803):
    if x in (228,566):
        box(x-8,785,16,20,'white',0)
    if x==113:
        data(x,717,x,868,False)
    elif x==228:
        data(x,868,x,717,False)
    else:
        data(x,717,x,868)
box(75,868,784,145,GREEN)
label(467,903,'私有存储',27,True)
for k in range(16):
    box(90+48*k,938,34,54,'#badbbe',1.5)

# Cluster-level resource allocation, event coordination and shared memory.
box(930,270,472,134,GOLD)
label(1166,295,'上下文控制器',27,True)
for k in range(2):
    block(946+228*k,317,212,40,f'上下文 {k}','white',24)
label(1166,380,'计算核心、共享存储与同步资源的分配',24)
ctrl(1166,404,1166,445)
block(930,445,472,50,'全局同步单元',GOLD,27,True)
box(930,625,472,408,sw=2.5)
for k in range(4):
    x=930+120*k
    ctrl(x+56,495,x+56,533,True)
    box(x,533,112,56,BLUE,3 if not k else 1.8,navy if not k else INK)
    label(x+56,561,'计算核心',23,True)
    data(x+56,589,x+56,641)
for y,v in [(270,533),(1033,589)]:
    line(880,y,930,v,1.8,navy,'7 6')
block(947,641,438,44,'仲裁器',gray,25)
data(1166,685,1166,721)
box(947,721,438,83,GREEN)
label(1166,744,'共享存储',26,True)
for i in range(8):
    box(960+52*i,765,48,27,'#badbbe',1.5)
data(1166,804,1166,840)
# Show both read engines and both write engines at the same height.
box(947,840,438,177,BLUE)
label(1166,864,'共享 DMA',26,True)
for index, name in enumerate(('读引擎', '读引擎', '写引擎', '写引擎')):
    block(959+106*index,898,96,104,name,'white',23)
# Global events belong to the logical flows, not individual physical engines.
ctrl(1438,470,1402,470)
line(1438,470,1438,864,2.6,navy,'9 6')
ctrl(1438,864,1385,864)
block(54,1082,1391,54,'片上系统互连',gray,26,True)
data(1166,1017,1166,1082)
export('fig02_hardware')
