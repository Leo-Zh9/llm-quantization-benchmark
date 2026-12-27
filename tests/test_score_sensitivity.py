import pytest

from qrc.score_sensitivity import exact_code, full_text, literal_tools, math_explicit_none
from qrc import suites


def test_archive_length():
    assert full_text({"content": "x" * 1499})
    assert not full_text({"content": "x" * 1500})
    assert full_text({"content": "x" * 1500, "content_chars": 1500})
    with pytest.raises(ValueError, match="length"):
        full_text({"content": "x", "content_chars": 2})


def test_alternate_math_preserves_zero():
    item = {"answer": "0"}
    response = {"content": "Answer: 0\nWorking: 15"}
    assert not suites.math_score(item, response)
    assert math_explicit_none(item, response)


def test_exact_retrieval_distinguishes_formatting():
    item = {"needles": [{"code": "123456"}], "ask": 0}
    assert suites.longctx_score(item, {"content": "The answer is 123456."})
    assert not exact_code(item, {"content": "The answer is 123456."})
    assert exact_code(item, {"content": " 123456\n"})


def test_literal_tools_does_not_change_frozen_scorer():
    item = {"answer": [{"f": {"expression": ["x**3"]}}]}
    response = {"tool_calls": [{"name": "f", "arguments": {"expression": "x^3"}}]}
    assert suites.tools_score(item, response)
    assert not literal_tools(item, response)
    assert suites.tools_score(item, response)
