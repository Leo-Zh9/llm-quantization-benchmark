import copy
import hashlib
import io
import zipfile
from types import SimpleNamespace

import pytest

from qrc import controlled_recipe as recipe


def header(kind="Q4_K"):
    return {"metadata": {}, "bits_per_parameter": 4.5, "header_bytes": 32,
            "tensors": [{"name": "blk.0.attn_q.weight", "dims": [256, 2],
                         "type": kind, "offset": 0, "params": 512}]}


def test_assignments_are_exact_regexes():
    assert recipe.assignment(header()) == r"^blk\.0\.attn_q\.weight$=Q4_K" + "\n"
    row = header()
    row["tensors"].append(row["tensors"][0])
    with pytest.raises(ValueError, match="duplicate"):
        recipe.assignment(row)


def test_shape_and_type_mismatch():
    row = header()
    wrong = header("Q6_K")
    recipe.require_shapes(row, wrong)
    with pytest.raises(ValueError, match="substituted"):
        recipe.verify_output(row, wrong, False)
    wrong["tensors"][0]["dims"] = [512, 1]
    with pytest.raises(ValueError, match="names or shapes"):
        recipe.require_shapes(row, wrong)


def test_matrix_metadata():
    expected = header()
    row = copy.deepcopy(expected)
    row["metadata"] = {"quantize.imatrix.file": "calibration.gguf",
                       "quantize.imatrix.dataset": "wiki.train.raw",
                       "quantize.imatrix.chunks_count": recipe.CHUNKS,
                       "quantize.imatrix.entries_count": 256}
    recipe.verify_output(expected, expected, False)
    recipe.verify_output(expected, row, True)
    with pytest.raises(ValueError, match="uncalibrated"):
        recipe.verify_output(expected, row, False)
    row["metadata"]["quantize.imatrix.chunks_count"] -= 1
    with pytest.raises(ValueError, match="calibration metadata"):
        recipe.verify_output(expected, row, True)


def test_matrix_log_count():
    line = "compute_imatrix: computing over 128 chunks, n_ctx=512, batch_size=512, n_seq=1"
    assert recipe.check_matrix_log(line)["nominal_token_positions"] == 65536
    with pytest.raises(ValueError, match="count"):
        recipe.check_matrix_log(line.replace("128", "127"))
    with pytest.raises(ValueError, match="count"):
        recipe.check_matrix_log(line + "\n" + line)


def test_imatrix_command_enables_required_debug_save_marker():
    assert recipe.imatrix_args("llama-imatrix", "source.gguf", "wiki.train.raw", "calibration.gguf") == [
        "llama-imatrix", "-m", "source.gguf", "-f", "wiki.train.raw", "-o", "calibration.gguf",
        "-c", 512, "-b", 512, "--chunks", 128, "-ngl", 99, "-t", 4, "-lv", 5]


def test_train_split_and_checksum(tmp_path, monkeypatch):
    train = b"train corpus"
    monkeypatch.setattr(recipe, "TRAIN_SHA", hashlib.sha256(train).hexdigest())
    monkeypatch.setattr(recipe, "TRAIN_BYTES", len(train))
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(recipe.TRAIN_MEMBER, train)
        z.writestr("wikitext-2-raw/wiki.test.raw", b"test corpus")
    output = tmp_path / "wiki.train.raw"
    recipe.calibration_text(output, archive)
    assert output.read_bytes() == train
    assert list(tmp_path.iterdir()) == [output]
    output.write_bytes(b"other corpus")
    with pytest.raises(ValueError, match="checksum"):
        recipe.require_train(output)


def test_packed_hash_ignores_header_and_detects_weight_change(tmp_path):
    path = tmp_path / "a.gguf"
    data = b"a" * 288
    path.write_bytes(b"x" * 32 + data)
    digest = recipe.packed_sha(recipe.payload_hashes(path, header()))
    path.write_bytes(b"y" * 32 + data)
    assert recipe.packed_sha(recipe.payload_hashes(path, header())) == digest
    path.write_bytes(b"y" * 32 + b"z" + data[1:])
    assert recipe.packed_sha(recipe.payload_hashes(path, header())) != digest
    path.write_bytes(b"y" * 32 + data[:-1])
    with pytest.raises(ValueError, match="truncated"):
        recipe.packed_sha(recipe.payload_hashes(path, header()))


def test_build_attestation_is_exact():
    recipe.require_build("build 13350, commit 557d16642")
    with pytest.raises(ValueError, match="unexpected"):
        recipe.require_build("build 13350, commit aaaa11111")
    with pytest.raises(ValueError, match="missing"):
        recipe.require_build("usage: llama-quantize")
    with pytest.raises(ValueError, match="conflicting"):
        recipe.require_build("build 13350, commit 557d16642\nbuild 13349, commit aaaa11111")


def test_gpu_identity(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    def smi(args, **kwargs):
        assert args[:3] == ["nvidia-smi", "-i", "0"]
        return SimpleNamespace(stdout="0, GPU-1234, 00000000:00:05.0, Tesla T4, 15360, 550.90\n")
    monkeypatch.setattr(recipe.subprocess, "run", smi)
    gpu = recipe.selected_gpu()
    assert gpu["uuid"] == "GPU-1234"
    assert gpu["physical_index"] == 0
    assert recipe.os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-1234"
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES=0"):
        recipe.selected_gpu()


def test_f32_only_difference_rejected():
    row = header()
    row["tensors"].append({"name": "norm.weight", "type": "F32", "dims": [2]})
    none = {"blk.0.attn_q.weight": "a", "norm.weight": "a"}
    cal = {"blk.0.attn_q.weight": "a", "norm.weight": "b"}
    result = recipe.compare_payloads(row, none, cal)
    assert result["changed_tensors_by_type"] == {"F32": 1}
    with pytest.raises(ValueError, match="nonquantized"):
        recipe.require_payload_contrast(result)
    recipe.require_payload_contrast(recipe.compare_payloads(
        row, none, {"blk.0.attn_q.weight": "c", "norm.weight": "a"}))
    with pytest.raises(ValueError, match="no quantized"):
        recipe.require_payload_contrast(recipe.compare_payloads(row, none, none))


def test_matrix_completion_independent_of_announced_chunks(tmp_path):
    matrix = tmp_path / "calibration.gguf"
    row = header()
    row["metadata"] = {"general.type": "imatrix", "imatrix.chunk_count": 128,
                       "imatrix.chunk_size": 512, "imatrix.datasets": [str(tmp_path / "wiki.train.raw")]}
    announce = "compute_imatrix: computing over 128 chunks, n_ctx=512, batch_size=512, n_seq=1"
    done = f"\nsave_imatrix: stored collected data after 128 chunks in {matrix}"
    record, complete = recipe.verify_matrix(row, announce, matrix)
    assert not complete
    assert record["save_events"] == []
    assert record["nominal_token_positions"] == 65536
    record, complete = recipe.verify_matrix(row, announce + done, matrix)
    assert complete and record["recorded_chunks"] == 128
    row["metadata"]["imatrix.chunk_count"] = 127
    assert not recipe.verify_matrix(row, announce + done, matrix)[1]
    row["metadata"]["imatrix.chunk_count"] = 128
    log = announce + done + "\nsave_imatrix: entry 'x' has partial data (50.00%)"
    record, complete = recipe.verify_matrix(row, log, matrix)
    assert complete and record["coverage_warnings"]
    assert recipe.coverage_warnings("llama_model_quantize_impl: 3 quantizable tensors have no imatrix data:")
    assert not recipe.coverage_warnings("applying manual override: Q4_K -> Q6_K")


def test_b13350_serializes_trailing_singletons_without_changing_shapes():
    # Match the pinned writer: a source stores the actual rank, but output
    # always stores 4 axes. Both a vector and matrix retain all extents.
    source = header()
    source["tensors"].append({"name": "norm.weight", "type": "F32", "dims": [2048]})
    original = copy.deepcopy(source)
    produced = copy.deepcopy(source)
    produced["tensors"][0]["dims"] = [256, 2, 1, 1]
    produced["tensors"][1]["dims"] = [2048, 1, 1, 1]
    recipe.require_shapes(source, produced)
    recipe.verify_output(source, produced, False)
    assert recipe.tensor_map(source) == recipe.tensor_map(produced)
    assert source == original  # raw source descriptors remain available
    assert produced["tensors"][1]["dims"] == [2048, 1, 1, 1]


@pytest.mark.parametrize("dims", [[], [256, 0], [256, -1], [1, 2, 3, 4, 5], [1.5], [True]])
def test_canonical_shape_rejects_invalid_extents(dims):
    with pytest.raises(ValueError, match="invalid tensor dimensions"):
        recipe.canonical_shape(dims)


def test_canonical_shape_does_not_hide_transposed_or_renamed_tensor():
    expected = header()
    produced = copy.deepcopy(expected)
    produced["tensors"][0]["dims"] = [256, 1, 2, 1]
    with pytest.raises(ValueError, match="names or shapes"):
        recipe.require_shapes(expected, produced)
    with pytest.raises(ValueError, match="substituted"):
        recipe.verify_output(expected, produced, False)
    produced["tensors"][0]["dims"] = [256, 2, 1, 1]
    produced["tensors"][0]["name"] = "different.weight"
    with pytest.raises(ValueError, match="names or shapes"):
        recipe.require_shapes(expected, produced)
    with pytest.raises(ValueError, match="substituted"):
        recipe.verify_output(expected, produced, False)
    produced["tensors"][0]["name"] = expected["tensors"][0]["name"]
    produced["tensors"][0]["type"] = "Q6_K"
    with pytest.raises(ValueError, match="substituted"):
        recipe.verify_output(expected, produced, False)
