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
