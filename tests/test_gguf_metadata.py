import struct
import pytest
from qrc.gguf_metadata import summarize

def fixture(kind=0):
    def string(s):
        return struct.pack("<Q",len(s))+s
    data=b"GGUF"+struct.pack("<IQQ",3,1,0)
    data+=string(b"weight")+struct.pack("<IQIQ",1,32,kind,0)
    data+=b'\0'*(-len(data)%32)
    return data

def test_metadata_counts_exact_payload():
    data=fixture()
    row=summarize(data,len(data)+128)
    assert row["parameters"]==32
    assert row["bits_per_parameter"]==32
    assert row["parameters_by_type"]=={"F32":32}

def test_file_size_mismatch_rejected():
    data=fixture()
    with pytest.raises(ValueError,match="file length"):
        summarize(data,len(data)+512)

def test_unknown_type_rejected():
    data=fixture(99)
    with pytest.raises(ValueError,match="unhandled quantization"):
        summarize(data,len(data)+128)

def test_truncated_prefix_rejected():
    with pytest.raises(ValueError,match="incomplete header"):
        summarize(fixture()[:28],128)

def test_imatrix_dataset_and_chunk_metadata_retained():
    def string(s):
        s = s.encode()
        return struct.pack("<Q", len(s)) + s
    data = b"GGUF" + struct.pack("<IQQ", 3, 1, 3)
    data += string("imatrix.datasets") + struct.pack("<IIQ", 9, 8, 1) + string("/tmp/wiki.train.raw")
    data += string("imatrix.chunk_count") + struct.pack("<II", 4, 128)
    data += string("imatrix.chunk_size") + struct.pack("<II", 4, 512)
    data += string("weight") + struct.pack("<IQIQ", 1, 32, 0, 0)
    data += b"\0" * (-len(data) % 32)
    meta = summarize(data, len(data) + 128)["metadata"]
    assert meta == {"imatrix.datasets": ["/tmp/wiki.train.raw"], "imatrix.chunk_count": 128,
                    "imatrix.chunk_size": 512}


def metadata_fixture(kvs=(), tensors=((b"weight", (64, 2), 6, 0),)):
    def string(s):
        return struct.pack("<Q",len(s))+s
    data=b"GGUF"+struct.pack("<IQQ",3,len(tensors),len(kvs))
    for key,kind,payload in kvs:
        data+=string(key)+struct.pack("<I",kind)+payload
    for name,dims,kind,offset in tensors:
        data+=string(name)+struct.pack("<I",len(dims))+struct.pack("<"+"Q"*len(dims),*dims)+struct.pack("<IQ",kind,offset)
    return data+b"\0"*(-len(data)%32)


@pytest.mark.parametrize(("kind","type_name","block_bytes"),[(6,"Q5_0",22),(7,"Q5_1",24)])
def test_q5_legacy_exact_block_sizes(kind,type_name,block_bytes):
    data=metadata_fixture(tensors=((b"weight",(64,2),kind,0),))
    row=summarize(data,len(data)+4*block_bytes)
    assert row["parameters"]==128
    assert row["bits_per_parameter"]==8*block_bytes/32
    assert row["parameters_by_type"]=={type_name:128}
    with pytest.raises(ValueError,match="file length"):
        summarize(data,len(data)+4*block_bytes-1)
    with pytest.raises(ValueError,match="file length"):
        summarize(data,len(data)+4*block_bytes+32)
    wrong=metadata_fixture(tensors=((b"weight",(16,2),kind,0),))
    with pytest.raises(ValueError,match="block shape"):
        summarize(wrong,len(wrong)+block_bytes)


def test_model_metadata_is_opt_in_and_exact(tmp_path):
    from qrc.controlled_recipe import local_header
    template=b"{{ messages }}\n"
    kvs=((b"tokenizer.chat_template",8,struct.pack("<Q",len(template))+template),
         (b"exaone4.context_length",4,struct.pack("<I",65536)),
         (b"exaone4.block_count",4,struct.pack("<I",30)),
         (b"tokenizer.ggml.model",8,struct.pack("<Q",3)+b"bpe"))
    data=metadata_fixture(kvs,tensors=((b"weight",(32,),0,0),))
    full=data+b"\0"*128
    path=tmp_path/"model.gguf"
    path.write_bytes(full)
    default=summarize(data,len(full))
    rich=summarize(data,len(full),model_metadata=True)
    assert default["metadata"]=={"exaone4.block_count":30}
    assert rich["metadata"]=={"exaone4.block_count":30,"exaone4.context_length":65536,
                              "tokenizer.chat_template":template.decode()}
    assert local_header(path)==default
    assert local_header(path,model_metadata=True)==rich
    assert {k:v for k,v in rich.items() if k!="metadata"}=={k:v for k,v in default.items() if k!="metadata"}


def test_compatibility_rejects_ambiguous_metadata_and_tensor_identity():
    pair=(b"exaone4.context_length",4,struct.pack("<I",65536))
    data=metadata_fixture((pair,pair),tensors=((b"weight",(32,),0,0),))
    with pytest.raises(ValueError,match="duplicate metadata"):
        summarize(data,len(data)+128,model_metadata=True)
    data=metadata_fixture(tensors=((b"weight",(32,),6,0),(b"weight",(32,),7,32)))
    with pytest.raises(ValueError,match="tensor name"):
        summarize(data,len(data)+56,model_metadata=True)
    data=metadata_fixture(tensors=((b"weight",(64,),6,0),(b"second",(32,),7,32)))
    with pytest.raises(ValueError,match="overlapping"):
        summarize(data,len(data)+56,model_metadata=True)
