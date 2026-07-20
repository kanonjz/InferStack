import json

import httpx
import respx
from fastapi.testclient import TestClient

from inferstack.app import create_app
from inferstack.config import Settings


def settings(**overrides: object) -> Settings:
    return Settings(
        vllm_base_url="http://model.local",
        max_concurrent_requests=2,
        max_queue_size=2,
        **overrides,
    )


def test_liveness() -> None:
    with TestClient(create_app(settings())) as client:
        assert client.get("/health/live").json() == {"status": "ok"}


@respx.mock
def test_readiness_reflects_upstream() -> None:
    respx.get("http://model.local/health").mock(return_value=httpx.Response(200))
    with TestClient(create_app(settings())) as client:
        assert client.get("/health/ready").status_code == 200


@respx.mock
def test_readiness_fails_when_upstream_is_down() -> None:
    respx.get("http://model.local/health").mock(side_effect=httpx.ConnectError("no route"))
    with TestClient(create_app(settings())) as client:
        assert client.get("/health/ready").status_code == 503


@respx.mock
def test_non_streaming_proxy_and_usage() -> None:
    payload = {
        "id": "cmpl-1",
        "choices": [{"message": {"role": "assistant", "content": "hello"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
    }
    route = respx.post("http://model.local/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=payload)
    )
    with TestClient(create_app(settings())) as client:
        response = client.post(
            "/v1/chat/completions", json={"model": "default", "messages": [], "stream": False}
        )
    assert response.status_code == 200
    assert response.json() == payload
    assert json.loads(route.calls[0].request.content)["model"] == "default"


@respx.mock
def test_streaming_proxy() -> None:
    respx.post("http://model.local/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            content=b'data: {"choices":[]}\n\ndata: [DONE]\n\n',
            headers={"content-type": "text/event-stream"},
        )
    )
    with TestClient(create_app(settings())) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "default", "messages": [], "stream": True},
        ) as response:
            body = b"".join(response.iter_bytes())
    assert response.status_code == 200
    assert b"[DONE]" in body


def test_api_key_and_unsupported_route() -> None:
    with TestClient(create_app(settings(public_api_key="secret"))) as client:
        assert client.get("/v1/models").status_code == 401
        assert (
            client.get("/v1/not-real", headers={"Authorization": "Bearer secret"}).status_code
            == 404
        )


def test_invalid_json_object() -> None:
    with TestClient(create_app(settings())) as client:
        response = client.post(
            "/v1/completions", content="[]", headers={"content-type": "application/json"}
        )
    assert response.status_code == 400


def test_metrics_endpoint() -> None:
    with TestClient(create_app(settings())) as client:
        response = client.get("/metrics")
    assert response.status_code == 200
    assert "inferstack_requests_total" in response.text
