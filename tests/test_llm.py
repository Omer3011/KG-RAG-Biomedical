"""Cache, retry and daily-quota behaviour of GeminiLLM, using a fake client (no network)."""
import httpx
import pytest

from kg_rag.pipeline import llm as llm_mod
from kg_rag.pipeline.llm import GeminiLLM, QuotaExhausted, RateLimiter, ResponseCache


class APIError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class FakeModels:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return type("R", (), {"text": item})()


def make_llm(tmp_path, script):
    llm = GeminiLLM.__new__(GeminiLLM)
    llm.client = type("C", (), {"models": FakeModels(script)})()
    llm.model, llm.temperature, llm.calls, llm.exhausted = "gemini-test", 0.0, 0, False
    llm.limiter = RateLimiter(0)
    llm.cache = ResponseCache(tmp_path / "c.sqlite")
    llm._config = lambda sp: None
    return llm


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(GeminiLLM._call.retry, "sleep", lambda s: None)


def test_cache_hit_avoids_second_call(tmp_path):
    llm = make_llm(tmp_path, ['{"answer": "HLA-B"}'])
    assert llm.generate("p", "s") == llm.generate("p", "s") == '{"answer": "HLA-B"}'
    assert llm.client.models.calls == 1 and llm.is_cached("p", "s")


def test_per_minute_429_is_retried(tmp_path):
    llm = make_llm(tmp_path, [APIError(429, "RESOURCE_EXHAUSTED GenerateRequestsPerMinute"), "ok"])
    assert llm.generate("p", "s") == "ok"


def test_daily_quota_stops_without_retry_and_blocks_further_calls(tmp_path):
    llm = make_llm(tmp_path, [APIError(429, "Quota exceeded: GenerateRequestsPerDayPerProjectPerModel"), "never"])
    with pytest.raises(QuotaExhausted):
        llm.generate("p", "s")
    with pytest.raises(QuotaExhausted):
        llm.generate("q", "s")
    assert llm.client.models.calls == 1 and not llm.is_cached("p", "s")


def test_rate_limiter_spacing(monkeypatch):
    t = {"now": 0.0}
    slept = []
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: t["now"])
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: slept.append(s))
    lim = RateLimiter(rpm=6)  # one call every 10 s
    lim.wait(); lim.wait(); lim.wait()
    assert slept == [10.0, 20.0]


@pytest.mark.parametrize("error", [
    httpx.ConnectError("getaddrinfo failed"),
    httpx.RemoteProtocolError("Server disconnected without sending a response."),
])
def test_network_drop_is_retried(tmp_path, error):
    llm = make_llm(tmp_path, [error, "ok"])
    assert llm.generate("p", "s") == "ok"
    assert llm.client.models.calls == 2
