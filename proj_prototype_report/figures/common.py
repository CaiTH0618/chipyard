from pathlib import Path
from subprocess import run

ROOT = Path(__file__).resolve().parents[1]
INK = '#202d38'
BLUE, GREEN, GOLD = '#e0edf9', '#e4f1e6', '#fff1d2'
parts = []

def start(w,h):
    parts[:] = [f'<svg xmlns="http://www.w3.org/2000/svg" width="160mm" height="{160*h/w}mm" viewBox="0 0 {w} {h}" font-family="Source Han Serif SC,serif" fill="{INK}">']
    box(0,0,w,h,'white',0)

def box(x,y,w,h,fill='white',sw=2,stroke=INK):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

def label(x,y,s,size=26,bold=False,color=INK,anchor='middle'):
    parts.append(f'<text x="{x}" y="{y+size*.34}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{s}</text>')

def line(x,y,u,v,sw=2,color=INK,dash='none'):
    parts.append(f'<path d="M{x} {y} L{u} {v}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-dasharray="{dash}"/>')

def arrow(x,y,u,v,both=False,control=False,sw=2.6,tail_gap=0):
    color = '#315d91' if control else INK
    length = ((u-x)**2 + (v-y)**2)**0.5
    dx,dy = (u-x)/length, (v-y)/length
    gap = 0
    span = length - tail_gap - gap
    head = min(14 if sw>3 else 11, span*(0.32 if both else 0.48))
    half = head*0.59
    width = min(sw,head*0.55)

    def point(t, offset=0):
        return x+t*dx-offset*dy, y+t*dy+offset*dx

    # End the shaft at the base of each triangle, leaving its tip sharp.
    a = tail_gap + (head-0.5 if both else 0)
    b = length-gap-head+0.5
    dash = 'none'
    if control:
        unit = (b-a)/9
        dash = f'{unit} {unit}'
    line(*point(a),*point(b),width,color,dash)
    tips = [(length-gap,-head)]
    if both:
        tips.append((tail_gap,head))
    for t,delta in tips:
        vertices = [point(t),point(t+delta,half),point(t+delta,-half)]
        coords = ' '.join(f'{px},{py}' for px,py in vertices)
        parts.append(f'<polygon points="{coords}" fill="{color}"/>')

def export(name):
    path = ROOT/'img'/name
    path.parent.mkdir(exist_ok=True)
    svg = path.with_suffix('.svg')
    svg.write_text('\n'.join(parts+['</svg>']))
    for fmt in ['pdf','png']:
        run(['rsvg-convert','-f',fmt,'-d','600','-p','600','-o',path.with_suffix('.'+fmt),svg],check=True)
