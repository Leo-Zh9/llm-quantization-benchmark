"""Read little-endian GGUF v3 metadata/tensor descriptors from a bounded prefix."""
import argparse
import collections
import json
import math
import re
import struct
import urllib.request
from urllib.parse import quote

from .config import load_model

SIZES={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
FORMATS={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
# llama.cpp b13350 GGML_QUANT_SIZES, only the types used in the inspected ladders.
BLOCKS={0:("F32",1,4),1:("F16",1,2),30:("BF16",1,2),6:("Q5_0",32,22),7:("Q5_1",32,24),8:("Q8_0",32,34),12:("Q4_K",256,144),13:("Q5_K",256,176),14:("Q6_K",256,210),23:("IQ4_XS",256,136)}
PREFIX_BYTES=16*1024*1024


def inspect(data, *, model_metadata=False):
    # Model compatibility checks need the embedded chat template and context.
    # Keep this opt-in: historical recipe hashes use the original projection.
    pos=0
    def read(fmt):
        nonlocal pos
        size=struct.calcsize("<"+fmt)
        if pos+size>len(data): raise ValueError("incomplete header")
        value=struct.unpack_from("<"+fmt,data,pos)
        pos+=size
        return value[0] if len(value)==1 else value
    def skip(n):
        nonlocal pos
        if n<0 or pos+n>len(data): raise ValueError("incomplete header")
        pos+=n
    def string(keep=True):
        n=read("Q")
        if not keep: skip(n);return None
        start=pos;skip(n)
        return data[start:pos].decode("utf-8")
    def value(kind,keep=False,keep_array=False):
        if kind in SIZES:
            if keep:return read(FORMATS[kind])
            skip(SIZES[kind]);return None
        if kind==8:return string(keep)
        if kind==9:
            item=read("I");count=read("Q")
            if item in SIZES:skip(count*SIZES[item])
            elif item==8:
                if keep_array:
                    if count>100000: raise ValueError("unreasonable string array count")
                    return [string() for _ in range(count)]
                for _ in range(count):string(False)
            else:raise ValueError("unsupported array type")
            return None
        raise ValueError(f"unknown metadata type {kind}")
    if data[:4]!=b"GGUF":raise ValueError("not GGUF")
    skip(4)
    version=read("I")
    if version!=3:raise ValueError("unsupported GGUF version")
    n_tensors,n_kv=read("QQ")
    if n_tensors>100000 or n_kv>100000:raise ValueError("unreasonable header counts")
    meta={}
    metadata_keys=set()
    for _ in range(n_kv):
        key=string();kind=read("I")
        if model_metadata and key in metadata_keys:
            raise ValueError("duplicate metadata key")
        metadata_keys.add(key)
        keep=key.startswith(("general.","quantize.","imatrix.")) or key.endswith((".block_count",".embedding_length"))
        if model_metadata:
            keep=keep or key=="tokenizer.chat_template" or key.endswith(".context_length")
        val=value(kind,keep,key=="imatrix.datasets")
        if val is not None:meta[key]=val
    tensors=[]
    tensor_names=set()
    for _ in range(n_tensors):
        name=string();nd=read("I")
        if model_metadata and (not name or name in tensor_names):
            raise ValueError("duplicate or empty tensor name")
        tensor_names.add(name)
        if not 1<=nd<=4:raise ValueError("invalid tensor dimensions")
        dims=[read("Q") for _ in range(nd)]
        kind=read("I");offset=read("Q")
        tensors.append(dict(name=name,dims=dims,type=kind,offset=offset,params=math.prod(dims)))
    align=meta.get("general.alignment",32)
    if not isinstance(align,int) or align<1 or align & (align-1): raise ValueError("invalid alignment")
    header_bytes=(pos+align-1)//align*align
    counts=collections.Counter()
    for t in tensors: counts[t["type"]]+=t["params"]
    return {"meta":meta,"tensors":tensors,"parameters_by_type":dict(counts),"header_bytes":header_bytes}


def summarize(data, file_bytes, *, model_metadata=False):
    result=inspect(data,model_metadata=model_metadata)
    counts=collections.Counter()
    tensors=result["tensors"]
    spans=[]
    for t in tensors:
        if t["type"] not in BLOCKS:
            raise ValueError(f"unhandled quantization type {t['type']}")
        name,block,block_bytes=BLOCKS[t["type"]]
        if t["dims"][0]%block or any(n<=0 for n in t["dims"]):
            raise ValueError("invalid block shape")
        size=t["params"]//block*block_bytes
        alignment=result["meta"].get("general.alignment",32)
        if t["offset"]%alignment:
            raise ValueError("unaligned tensor")
        spans.append((t["offset"],size))
        counts[name]+=t["params"]
        t["type"]=name
    spans.sort()
    if not spans or any(a+n>b for (a,n),(b,_) in zip(spans,spans[1:])):
        raise ValueError("overlapping or absent tensor ranges")
    end=result["header_bytes"]+spans[-1][0]+spans[-1][1]
    if not 0<=file_bytes-end<alignment:
        raise ValueError("tensor descriptors disagree with file length")
    n=sum(counts.values())
    return {"header_bytes":result["header_bytes"],"file_bytes":file_bytes,"parameters":n,
            "bits_per_parameter":8*sum(size for _,size in spans)/n,
            "parameters_by_type":dict(counts),"tensors":tensors,"metadata":result["meta"]}


def fetch_header(model, quant, *, model_metadata=False):
    if not re.fullmatch(r"[a-f0-9]{40}",model.revision):
        raise ValueError("model revision must be pinned")
    repo=quote(model.repo,safe="/")
    name=quote(model.quants[quant],safe="")
    url=f"https://huggingface.co/{repo}/resolve/{model.revision}/{name}"
    req=urllib.request.Request(url,headers={"Range":f"bytes=0-{PREFIX_BYTES-1}"})
    with urllib.request.urlopen(req,timeout=90) as response:
        match=re.fullmatch(r"bytes 0-(\d+)/(\d+)",response.headers.get("Content-Range",""))
        if response.status!=206 or not match:
            raise ValueError("server did not honor bounded byte range")
        end,total=map(int,match.groups())
        if end+1!=min(PREFIX_BYTES,total):
            raise ValueError("unexpected prefix range")
        data=response.read(end+1)
        if len(data)!=end+1:
            raise ValueError("short prefix response")
    return summarize(data,total,model_metadata=model_metadata)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("quant")
    parser.add_argument("--tensors",action="store_true",help="include tensor descriptors")
    args=parser.parse_args()
    result=fetch_header(load_model(args.model),args.quant)
    if not args.tensors:
        del result["tensors"]
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
