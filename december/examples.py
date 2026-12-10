"""Show the original and canonical rectangle on actual paired validation scenes."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from shapely.geometry import Polygon
from audit import ROOT,CACHE,OUT
import json

def main():
    src=np.load(CACHE/"val.npz"); data={k:src[k] for k in src.files}; found={}
    for i,name in enumerate(data["names"]):
        paths=[ROOT/f"{sen}/images/val/{name}.jpg" for sen in ("optical","sar")]
        if not all(p.is_file() for p in paths):continue
        lo,hi=data["offsets"][i:i+2]
        for j in range(lo,hi):
            pts=data["pts"][j];g=Polygon(pts);r=g.minimum_rotated_rectangle
            score=g.area/r.area
            tag="outside" if ((pts<0)|(pts>1)).any() else "skew" if score<.95 else "regular"
            if tag in found or g.area<.002:continue
            if tag=="regular" and score<.999:continue
            panels=[]
            for p in paths:
                im=Image.open(p).convert("RGB")
                xy=np.array(im.size);q=np.array(r.exterior.coords)[:4]
                both=pts*xy;center=both.mean(0);side=max(80,np.ptp(both,axis=0).max()*1.7)
                origin=center-side/2
                cut=im.crop(tuple([*origin,*(origin+side)])).resize((370,370))
                draw=ImageDraw.Draw(cut)
                for corners,color,width in [(q,"#ffbe29",5),(pts,"#0368d4",2)]:
                    a=[tuple(v) for v in (corners*xy-origin)*370/side]
                    draw.line(a+[a[0]],fill=color,width=width)
                panels.append(cut)
            out=Image.new("RGB",(748,370),"white");out.paste(panels[0]);out.paste(panels[1],(378,0))
            out.save(OUT/f"audit_{tag}.jpg",quality=94)
            found[tag]=dict(scene=str(name),index=int(j-lo),iou=float(score),cls=int(data["classes"][j]))
        if len(found)==3:break
    (OUT/"audit_examples.json").write_text(json.dumps(found,indent=2))
if __name__=="__main__":main()
