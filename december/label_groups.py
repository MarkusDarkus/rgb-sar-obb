"""Audit repeated annotations without conflating them with identical images."""
from collections import Counter
import hashlib,json
from audit import ROOT,OUT

def main():
    hashes={};result={};val_ids={}
    for split in ("val","train"):
        by_id={int(f.stem):hashlib.sha256(f.read_bytes()).digest()
               for f in (ROOT/f"optical/labels/{split}").glob("*.txt")}
        counts=Counter(by_id.values());hashes[split]=counts
        if split=="val":val_ids=by_id
        paired=[(k,k+56087) for k in by_id if k+56087 in by_id]
        result[split]=dict(files=len(by_id),unique_label_files=len(counts),
                repeat_histogram=dict(Counter(counts.values())),id_offset_pairs=len(paired),
                same_label_in_offset_pairs=sum(by_id[i]==by_id[j] for i,j in paired))
    result["shared_label_hashes"]=len(hashes["train"].keys()&hashes["val"].keys())
    result["val_files_with_label_hash_in_train"]=sum(n for h,n in hashes["val"].items() if h in hashes["train"])
    (OUT/"val_unique_to_split.txt").write_text("\n".join(str(k) for k,h in sorted(val_ids.items()) if h not in hashes["train"]))
    (OUT/"label_groups.json").write_text(json.dumps(result,indent=2));print(result)
if __name__=="__main__":main()
