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
