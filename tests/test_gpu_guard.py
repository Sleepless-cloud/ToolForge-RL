import pytest
from toolforge.utils.gpu_guard import assert_single_gpu, select_free_gpu, ensure_single_gpu_env


def test_assert_single_gpu_rejects_missing_or_multi():
    with pytest.raises(RuntimeError):
        assert_single_gpu({})
    with pytest.raises(RuntimeError):
        assert_single_gpu({"CUDA_VISIBLE_DEVICES": ""})
    with pytest.raises(RuntimeError):
        assert_single_gpu({"CUDA_VISIBLE_DEVICES": "0,1"})
    assert assert_single_gpu({"CUDA_VISIBLE_DEVICES": "1"}) == 1


def test_select_free_gpu_picks_max_free_memory(monkeypatch):
    monkeypatch.setattr(
        "toolforge.utils.gpu_guard._query_gpu_free_mb",
        lambda: [(0, 5507), (1, 81218), (3, 56575)],
    )
    assert select_free_gpu(min_free_mb=70000) == 1


def test_select_free_gpu_raises_when_none_idle(monkeypatch):
    monkeypatch.setattr(
        "toolforge.utils.gpu_guard._query_gpu_free_mb",
        lambda: [(0, 5507), (1, 12000)],
    )
    with pytest.raises(RuntimeError):
        select_free_gpu(min_free_mb=70000)


def test_ensure_single_gpu_env_respects_existing_or_selects(monkeypatch):
    env = {"CUDA_VISIBLE_DEVICES": "1"}
    assert ensure_single_gpu_env(env=env) == 1

    monkeypatch.setattr(
        "toolforge.utils.gpu_guard._query_gpu_free_mb",
        lambda: [(0, 5000), (1, 81000)],
    )
    empty_env = {}
    assert ensure_single_gpu_env(min_free_mb=70000, env=empty_env) == 1
    assert empty_env["CUDA_VISIBLE_DEVICES"] == "1"


def test_gpu_guard_cli_parses_min_free_mb(monkeypatch, capsys):
    import runpy, sys
    monkeypatch.setattr(
        "subprocess.check_output",
        lambda *a, **kw: "0, 59500\n1, 59900\n",
    )
    monkeypatch.setattr(sys, "argv", ["toolforge.utils.gpu_guard", "--min-free-mb", "50000"])
    runpy.run_module("toolforge.utils.gpu_guard", run_name="__main__")
    out = capsys.readouterr().out.strip()
    assert out == "1"
