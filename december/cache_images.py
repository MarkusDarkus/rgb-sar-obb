"""Prepare small rasters once. Resume after an interrupted download."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time,sys
import numpy as np
from PIL import Image
from audit import CACHE,ROOT,COUNTS

SIZE=112
def read_raster(path,code):
    with Image.open(path) as im:
        im.draft(code,(SIZE,SIZE))
        return np.array(im.convert(code).resize((SIZE,SIZE),Image.Resampling.BILINEAR)).reshape(SIZE,SIZE,-1)

def build(split,sensor):
    names=sorted(p.stem for p in (ROOT/f"optical/labels/{split}").glob("*.txt"))
    if len(names)!=COUNTS[split]:return False
    key=CACHE/f"{split}_{sensor}"; marker=key.with_suffix(".ready")
    if marker.is_file():return True
    fname=key.with_suffix(".npy");state=key.with_suffix(".progress")
    shape=(len(names),SIZE,SIZE,3 if sensor=="optical" else 1)
    arr=np.lib.format.open_memmap(fname,mode="r+" if fname.exists() else "w+",dtype=np.uint8,shape=shape)
    mask=np.memmap(state,mode="r+" if state.exists() else "w+",dtype=np.uint8,shape=(len(names),))
    index={k:i for i,k in enumerate(names)}
    paths=[p for p in (ROOT/f"{sensor}/images/{split}").glob("*.jpg") if not mask[index[p.stem]]]
    def resize(p):
        try:
            x=read_raster(p,"RGB" if sensor=="optical" else "L")
            i=index[p.stem];arr[i]=x.reshape(shape[1:]);mask[i]=1
        except OSError:pass
    with ThreadPoolExecutor(5) as pool:
        for _ in pool.map(resize,paths):pass
    arr.flush();mask.flush()
    if mask.all():marker.touch();return True
    return False

if __name__=="__main__":
    CACHE.mkdir(exist_ok=True,parents=True)
    while True:
        ready=[build(split,sensor) for split in ("val","train") for sensor in ("optical","sar")]
        if all(ready):break
        time.sleep(4)
