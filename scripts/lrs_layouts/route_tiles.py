import json
from PIL import Image, ImageDraw, ImageFont
import os; H=os.path.join(os.path.dirname(os.path.abspath(__file__)),"../../docs/lrs_extended_layouts/headroom"); d=json.load(open(os.path.join(H,"../route_paths/route_paths.json")))
COL={"A":"#e6194b","B":"#3cb44b","C":"#0082c8","D":"#f58230","E":"#911eb4","F":"#46f0f0","G":"#f032e6"}
try: F=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",22); f2=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
except Exception: F=f2=ImageFont.load_default()
ids=sorted({k[:-1] for k in d})
for lid in ids:
    g=json.load(open(f"{H}/e_{lid}_geom.json")); rows={r["route"]:r for r in json.load(open(f"{H}/e_{lid}.json")) if "error" not in r}
    xs=[v[0] for a,b in g["floors"] for v in (a,b)]; ys=[v[1] for a,b in g["floors"] for v in (a,b)]
    x0,x1,y0,y1=min(xs)-.15,max(xs)+.15,min(ys)-.15,max(ys)+.15
    S=min(300/(y1-y0),300/(x1-x0)); W,Hh=int((y1-y0)*S),int((x1-x0)*S)
    tiles=[]
    for rt in "ABCDEFG":
        im=Image.new("RGB",(W,Hh+34),(44,52,64)); dr=ImageDraw.Draw(im)
        T=lambda p:((y1-p[1])*S,(x1-p[0])*S+34)
        def rect(a,b,**kw):
            p,q=T(a),T(b); dr.rectangle([min(p[0],q[0]),min(p[1],q[1]),max(p[0],q[0]),max(p[1],q[1])],**kw)
        for a,b in g["floors"]: rect(a,b,fill=(236,238,240))
        for a,b in g["boxes"]: rect(a,b,fill=(120,128,138))
        k=f"{lid}{rt}"
        if rt in rows and k in d:
            r=rows[rt]; c=T(r["obs"]); rr=.3*S
            dr.ellipse([c[0]-rr,c[1]-rr,c[0]+rr,c[1]+rr],fill=(220,50,50))
            if d[k].get("p0"): dr.line([T(q) for q in d[k]["p0"]],fill=(150,160,175),width=3)
            p=d[k].get("p3")
            if p: dr.line([T(q) for q in p],fill=COL[rt],width=4)
            s=T(r["src"]); dr.ellipse([s[0]-6,s[1]-6,s[0]+6,s[1]+6],outline=(0,0,0),width=3,fill=(255,255,255))
            t=T(r["dst"]); dr.polygon([(t[0],t[1]-8),(t[0]-7,t[1]+6),(t[0]+7,t[1]+6)],fill=(0,0,0))
            cs=d[k]["cstar"]; dr.text((8,5),rt,fill=COL[rt],font=F); dr.text((34,9),f"c* {cs:.2f} m" if cs is not None else "c* –",fill=(255,255,255),font=f2)
        tiles.append(im)
    gap=8; out=Image.new("RGB",(4*W+3*gap,2*(Hh+34)+gap),(11,23,38))
    for i,t in enumerate(tiles): out.paste(t,((i%4)*(W+gap),(i//4)*(Hh+34+gap)))
    out.save(fos.path.join(H,f"../route_paths/p{lid}.webp"),quality=82)
print(len(ids))
