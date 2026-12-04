"""Read a bounded pilot directly from the published ZIP64 via HTTP ranges."""
import subprocess, zipfile, struct, zlib, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL="https://huggingface.co/datasets/wchao0601/m4-sar/resolve/e1609a2c7d2cacda10d4ad1e895df9627f37c236/M4-SAR.zip"
INDEX=0x4c4620c4b
SIZE=20531528868
ROOT=Path("data/m4")


def fetch(start,end):
    size=end-start
    assert 0<size<60_000_000
    data=subprocess.check_output(["curl","-fsSL","--retry","3","--max-time","180",
        "--range",f"{start}-{end-1}","--max-filesize",str(size),URL+f"?part={start}"])
    if len(data)!=size:
        raise IOError("Range request failed")
    return data


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    index=ROOT/"index"
    if not index.exists():
        index.write_bytes(fetch(INDEX,SIZE))
    import io
    buf=bytearray(index.read_bytes())
    struct.pack_into("<Q",buf,len(buf)-34,len(buf)-98)
    struct.pack_into("<Q",buf,len(buf)-50,0)
    z=zipfile.ZipFile(io.BytesIO(buf))
    paths=z.namelist()
    counts={s:sum(p.startswith(f"M4-SAR/optical/images/{s}/") and p.endswith(".jpg") for p in paths)
            for s in ["train","val","test"]}
    print(counts,flush=True)
    jobs=[["M4-SAR/default.txt"]]
    files=[p for p in paths if "/optical/images/train/" in p and p.endswith(".jpg")]
    for j in range(8):
        start=(2*j+1)*len(files)//16
        for sensor in ["optical","sar"]:
            names=[p.replace("/optical/","/"+sensor+"/") for p in files[start:start+12]]
            jobs.extend([names,[p.replace("/images/","/labels/").replace(".jpg",".txt") for p in names]])

    def get(names):
        infos=[z.getinfo(n) for n in names]
        lo=min(i.header_offset for i in infos)
        hi=max(i.header_offset+i.compress_size+1024 for i in infos)
        block=fetch(lo,hi)
        for i in infos:
            offset=i.header_offset-lo
            assert block[offset:offset+4]==b"PK\x03\x04"
            n,e=struct.unpack_from("<HH",block,offset+26)
            pos=offset+30+n+e
            raw=block[pos:pos+i.compress_size]
            if i.compress_type==8:
                raw=zlib.decompress(raw,-15)
            assert zlib.crc32(raw)==i.CRC
            p=ROOT/i.filename
            assert p.resolve().is_relative_to(ROOT.resolve())
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(raw)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get,jobs))
    Path("results/m4_archive.json").write_text(json.dumps(counts,indent=2))


if __name__=="__main__":
    main()
