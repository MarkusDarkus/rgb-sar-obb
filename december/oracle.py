"""Evaluate the frozen text classifier on every reference box of the official val set."""
import json
import numpy as np
import torch
from audit import CACHE,OUT
from benchmark import DEVICE,arrays
from validate import Text

@torch.inference_mode()
def main():
    d=arrays("val"); assert (CACHE/"val_optical.ready").exists()
    source=np.repeat(np.arange(len(d["names"])),np.diff(d["offsets"]))
    ids=np.flatnonzero(d["good"])
    clip=Text();cm=np.zeros((6,6),int)
    for start in range(0,len(ids),64):
        j=ids[start:start+64];im=source[j]
        pixels=torch.from_numpy(np.array(d["optical"][im])).permute(0,3,1,2).to(DEVICE).float()/255
        coords=torch.from_numpy(d["pts"][j]).to(DEVICE)[:,None]
        _,pred=clip.predict(pixels,coords)
        np.add.at(cm,(d["classes"][j],pred.flatten().cpu().numpy()),1)
        if start%16384==0:print(start,len(ids),flush=True)
    (OUT/"oracle_val.json").write_text(json.dumps(dict(total=int(cm.sum()),correct=int(cm.trace()),
                        confusion=cm.tolist(),input_size=112),indent=2))
if __name__=="__main__":main()
