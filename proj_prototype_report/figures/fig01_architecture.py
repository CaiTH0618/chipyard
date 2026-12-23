"""System deployment and functional paths, simplified at the SoC boundary."""
from common import start, box, label, arrow, export, parts, INK, BLUE, GREEN, GOLD

interconnect_top, interconnect_height = 1005, 46
hbm_top = interconnect_top + interconnect_height + 49
hbm_height = 43
fpga_top = 264
fpga_bottom = hbm_top + hbm_height + 14

start(1440,fpga_bottom+10)
gray = '#f1f4f7'

def header(x,y,w,s):
    label(x+w/2,y+39,s,34,True,'black')

def block(x,y,w,h,s,fill=gray,size=26):
    box(x,y,w,h,fill,1.8)
    label(x+w/2,y+h/2,s,size)

# Host software and the two directions of the physical PCIe link.
box(10,10,1420,168,sw=5)
header(10,10,1420,'主机')
block(36,85,431,70,'主机服务：装载程序、收发请求',GOLD)
block(535,85,365,70,'生成智算芯片程序',GOLD)
block(968,85,436,70,'模型导入、任务划分与算子编排',GOLD)
arrow(968,120,900,120)
arrow(535,120,467,120)
label(125,220,'PCIe',26,True)

# Leave a clear corridor through the board title for the PCIe link.
box(10,fpga_top,1420,fpga_bottom-fpga_top,sw=5)
header(10,fpga_top,1420,'FPGA')
box(35,344,180,719,gray)
block(47,440,156,101,'XDMA 接口','white',24)
arrow(70,155,70,440,sw=4)
arrow(180,440,180,155,sw=4)
bridge_top, bridge_height = 654, 98
interconnect_center = interconnect_top + interconnect_height / 2
arrow(125,541,125,bridge_top,True,sw=4)
block(47,bridge_top,156,bridge_height,'总线桥','white',24)
arrow(125,interconnect_center,125,bridge_top+bridge_height,sw=4)
box(235,344,1169,719)
label(820,384,'智算芯片片上系统',31,True)
hardware_top = 585
cluster_bottom = 940
control_bottom = 820
auxiliary_top = 852
software_top, software_bottom = 440, hardware_top - 12
for x,w,title,desc in [
    (255,252,'轻量级运行时','任务调度与资源管理'),
    (585,795,'智能计算处理器执行程序','计算核心程序与DMA程序')]:
    parts.append(
        f'<rect x="{x}" y="{software_top}" width="{w}" height="{software_bottom-software_top}" '
        f'rx="14" fill="{GOLD}" stroke="{INK}" stroke-width="2.4" stroke-dasharray="8 5"/>'
    )
    label(x+w/2,software_top+37,title,28,True)
    label(x+w/2,software_bottom-37,desc,25)
box(255,hardware_top,252,control_bottom-hardware_top,BLUE)
label(381,(hardware_top+control_bottom)/2,'控制处理器',29,True)
arrow(507,645,585,645,control=True)
arrow(585,735,507,735)
block(255,auxiliary_top,112,cluster_bottom-auxiliary_top,'中断管理',gray,23)
block(395,auxiliary_top,112,cluster_bottom-auxiliary_top,'调试单元',gray,23)
box(585,hardware_top,795,cluster_bottom-hardware_top)
label(982,614,'智能计算处理器',31,True)
block(602,642,761,45,'多个并行执行上下文',gray,25)
for k in range(4):
    x=602+193*k
    box(x,702,182,145)
    label(x+91,725,f'计算核心 {k}',25,True)
    block(x+9,747,164,40,'计算阵列',BLUE,24)
    block(x+9,797,164,40,'私有存储',GREEN,24)
    arrow(x+91,847,x+91,881,True,sw=4)
block(602,881,761,44,'共享片上存储',GREEN,25)
arrow(381,control_bottom,381,interconnect_top,True,sw=4)
# Instructions enter the cluster. DMA supports both reads and writes.
arrow(795,interconnect_top,795,cluster_bottom,sw=4)
label(817,972,'取指',25,anchor='start')
arrow(1090,cluster_bottom,1090,interconnect_top,True,sw=4)
label(1112,972,'数据搬运（DMA）',25,anchor='start')
block(255,interconnect_top,1125,interconnect_height,'片上系统互连',gray,27)
arrow(125,interconnect_center,255,interconnect_center,sw=4)
arrow(820,interconnect_top+interconnect_height,820,hbm_top,True,sw=5.5)
block(35,hbm_top,1369,hbm_height,'板载高带宽存储器（HBM）',GREEN,26)
export('fig01_architecture')
