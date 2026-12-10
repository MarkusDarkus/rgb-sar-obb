"""Count identical resized optical/SAR pairs across official partitions."""
import hashlib,json
from collections import Counter
import numpy as np
from audit import CACHE,OUT
def main():
    hashes={}
    for s in ("train","val"):
        assert all((CACHE/f"{s}_{m}.ready").exists() for m in ("optical","sar"))
        rgb,rad=[np.load(CACHE/f"{s}_{m}.npy",mmap_mode="r") for m in ("optical","sar")]
        keys=[]
        for a,b in zip(rgb,rad):
            h=hashlib.sha256();h.update(a);h.update(b);keys.append(h.digest())
        hashes[s]=Counter(keys)
    result=dict(shared_pairs=len(hashes["train"].keys()&hashes["val"].keys()),
                val_with_equal_input=sum(n for h,n in hashes["val"].items() if h in hashes["train"]),
                train_unique=len(hashes["train"]),val_unique=len(hashes["val"]))
    (OUT/"image_groups.json").write_text(json.dumps(result,indent=2));print(result)
if __name__=="__main__":main()
