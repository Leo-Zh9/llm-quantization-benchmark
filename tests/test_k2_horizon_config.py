from qrc.config import load_model


def test_k2_horizon_exact_publisher_config():
    m = load_model("k2-horizon-0.9b")
    assert (m.repo, m.revision, m.license, m.released) == (
        "IFM/K2-Horizon-0.9B-GGUF", "8935f25e917bdae94fb0878ca73811cf5503ffd1",
        "Apache-2.0", "2026-09-03",
    )
    assert m.reference == "BF16"
    assert list(m.quants) == ["BF16", "Q8_0", "Q5_K_M", "Q4_K_M"]
    assert m.quants == {role: f"K2-Horizon-1B-{role}.gguf" for role in m.quants}
    assert m.path("BF16").name == "K2-Horizon-1B-F16-from-BF16.gguf"
    assert m.server_args == ["--reasoning", "off"]
    assert m.chat_template_kwargs == {"enable_thinking": False}
