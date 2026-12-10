"""Fetch the official train/validation partitions using CRC-verified ZIP ranges."""
import concurrent.futures, io, random, struct, subprocess, time, zipfile, zlib
from pathlib import Path
from m4 import INDEX, ROOT, SIZE, URL, fetch

DEST=Path("data/m4_official")

def read_job(job):
    files=job
    marker=DEST/(".part-"+str(files[0].header_offset))
    if marker.is_file(): return
    lo=files[0].header_offset
    hi=files[-1].header_offset+files[-1].compress_size+800
    for attempt in range(5):
        try:
            buf=subprocess.check_output(["curl","-fsSL","--retry","2","--max-time","600","--range",f"{lo}-{hi-1}","--max-filesize",str(hi-lo),URL+f"?chunkdec={lo}-{hi}"])
            if len(buf)!=hi-lo: raise OSError("wrong range")
            break
        except (OSError,subprocess.CalledProcessError):
            if attempt==4: raise
            time.sleep(2**attempt)
    for info in files:
        i=info.header_offset-lo
        assert buf[i:i+4]==b"PK\x03\x04"
        n,e=struct.unpack_from("<HH",buf,i+26)
        k=i+30+n+e
        data=buf[k:k+info.compress_size]
        if info.compress_type==8: data=zlib.decompress(data,-15)
        assert zlib.crc32(data)==info.CRC
        dest=DEST/info.filename
        assert dest.resolve().is_relative_to(DEST.resolve())
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    marker.touch()

def main(workers=16,reverse=False):
    index=ROOT/"index"
    buf=bytearray(index.read_bytes() if index.exists() else fetch(INDEX,SIZE))
    struct.pack_into("<Q",buf,len(buf)-34,len(buf)-98)
    struct.pack_into("<Q",buf,len(buf)-50,0)
    z=zipfile.ZipFile(io.BytesIO(buf))
    DEST.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for kind in ("labels","images"):
        for split in ("val","train"):
            blocks=[]
            for sen in ("optical","sar"):
                paths=[x for x in z.infolist() if f"/{sen}/{kind}/{split}/" in x.filename and not x.is_dir()]
                chunk=[]
                for x in paths:
                    if chunk and x.header_offset-chunk[0].header_offset>=20_000_000:
                        blocks.append(chunk);chunk=[]
                    chunk.append(x)
                if chunk:blocks.append(chunk)
            random.Random(42).shuffle(blocks)
            jobs.extend(blocks)
    if reverse:jobs.reverse()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for i,_ in enumerate(pool.map(read_job,jobs)):
            if i%10==0:print(i+1,len(jobs),flush=True)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--reverse",action="store_true")
    args=parser.parse_args()
    main(args.workers,args.reverse)
