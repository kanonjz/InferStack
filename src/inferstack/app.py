import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import monotonic

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.middleware.base import RequestResponseEndpoint

from .admission import AdmissionController, QueueFullError, QueueTimeoutError
from .config import Settings, get_settings
from .metrics import (
    REQUEST_DURATION,
    REQUESTS,
    TIME_TO_FIRST_BYTE,
    TOKENS,
    UPSTREAM_DURATION,
)

LOGGER = logging.getLogger("inferstack")
PROXY_ROUTES = {"/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/models"}


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build an isolated application instance.

    Passing explicit settings makes tests deterministic; production uses the cached
    environment-derived settings. Shared clients and admission state are attached to
    ``app.state`` so their lifecycle follows the ASGI application rather than import
    time.
    """
    config = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Reusing one AsyncClient enables HTTP connection pooling to vLLM. Model
        # generations may legitimately run for minutes, hence separate connect and
        # overall timeouts rather than a single aggressive HTTP timeout.
        timeout = httpx.Timeout(
            config.upstream_timeout_seconds, connect=config.connect_timeout_seconds
        )
        app.state.client = httpx.AsyncClient(
            base_url=config.vllm_base_url.rstrip("/"), timeout=timeout
        )
        app.state.admission = AdmissionController(
            config.max_concurrent_requests, config.max_queue_size, config.queue_timeout_seconds
        )
        yield
        await app.state.client.aclose()

    app = FastAPI(
        title="InferStack Gateway",
        version="0.1.0",
        description="OpenAI-compatible, observable admission-control gateway for vLLM.",
        lifespan=lifespan,
    )

    async def authenticate(authorization: str | None = Header(default=None)) -> None:
        """Apply optional edge authentication without forwarding the public secret."""
        if config.public_api_key and authorization != f"Bearer {config.public_api_key}":
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    @app.middleware("http")
    async def request_metrics(request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Count all HTTP outcomes using bounded-cardinality route templates.

        Using the template (for example ``/v1/{path:path}``) avoids creating a new
        Prometheus series for every arbitrary URL. End-to-end duration is measured
        inside ``proxy`` because middleware returns before a streamed body completes.
        """
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            route_name = getattr(route, "path", "unmatched")
            REQUESTS.labels(route=route_name, method=request.method, status=str(status)).inc()

    @app.get("/health/live", include_in_schema=False)
    async def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready", include_in_schema=False)
    async def ready() -> JSONResponse:
        """Report ready only when the downstream model server answers successfully."""
        try:
            response = await app.state.client.get("/health", timeout=config.health_timeout_seconds)
            response.raise_for_status()
        except httpx.HTTPError:
            return JSONResponse({"status": "not_ready"}, status_code=503)
        return JSONResponse({"status": "ready"})

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.api_route("/v1/{path:path}", methods=["GET", "POST"], dependencies=[Depends(authenticate)])
    async def proxy(request: Request, path: str) -> Response:
        """Validate, admit, and proxy one supported OpenAI-compatible request.

        Streaming responses require manual context-manager entry: the admission slot
        must outlive this handler and remain held until the response iterator finishes
        or the client disconnects. The iterator's ``finally`` block performs cleanup.
        """
        received = monotonic()
        route = f"/v1/{path}"
        if route not in PROXY_ROUTES:
            raise HTTPException(status_code=404, detail="Unsupported OpenAI-compatible endpoint")

        # Inspect only the stream flag; the original bytes are forwarded unchanged so
        # this gateway does not accidentally alter model-specific request extensions.
        body = await request.body()
        stream = False
        if body:
            try:
                stream = bool(json.loads(body).get("stream", False))
            except (json.JSONDecodeError, AttributeError):
                raise HTTPException(
                    status_code=400, detail="Request body must be a JSON object"
                ) from None

        # Do not forward arbitrary hop-by-hop or client authorization headers. An
        # independently configured upstream key protects vLLM if it requires one.
        headers = {"content-type": request.headers.get("content-type", "application/json")}
        if config.upstream_api_key:
            headers["authorization"] = f"Bearer {config.upstream_api_key}"

        try:
            slot = app.state.admission.slot()
            await slot.__aenter__()
        except QueueFullError:
            return JSONResponse({"error": {"message": "request queue is full"}}, status_code=429)
        except QueueTimeoutError:
            return JSONResponse({"error": {"message": "request queue timeout"}}, status_code=503)

        started = monotonic()
        upstream_request = app.state.client.build_request(
            request.method, route, content=body, headers=headers
        )
        try:
            upstream = await app.state.client.send(upstream_request, stream=stream)
        except httpx.HTTPError as exc:
            await slot.__aexit__(type(exc), exc, exc.__traceback__)
            LOGGER.warning("upstream request failed", exc_info=exc)
            return JSONResponse({"error": {"message": "model server unavailable"}}, status_code=502)

        response_headers = {
            key: value
            for key, value in upstream.headers.items()
            if key.lower() in {"content-type", "x-request-id"}
        }

        if stream:

            async def chunks() -> AsyncIterator[bytes]:
                """Relay SSE bytes and retain resources through stream completion."""
                first = True
                try:
                    async for chunk in upstream.aiter_raw():
                        if first:
                            # This is transport-level time to first byte. The benchmark
                            # tool separately reports time to first non-empty token.
                            TIME_TO_FIRST_BYTE.labels(route=route).observe(monotonic() - started)
                            first = False
                        yield chunk
                finally:
                    # This path also runs on cancellation/client disconnect, preventing
                    # leaked HTTP connections and permanently occupied admission slots.
                    REQUEST_DURATION.labels(route=route, stream="true").observe(
                        monotonic() - received
                    )
                    UPSTREAM_DURATION.labels(route=route, stream="true").observe(
                        monotonic() - started
                    )
                    await upstream.aclose()
                    await slot.__aexit__(None, None, None)

            return StreamingResponse(
                chunks(), status_code=upstream.status_code, headers=response_headers
            )

        # Non-streaming responses can release their slot before returning because the
        # entire upstream body has already been buffered into gateway memory.
        content = await upstream.aread()
        await upstream.aclose()
        await slot.__aexit__(None, None, None)
        REQUEST_DURATION.labels(route=route, stream="false").observe(monotonic() - received)
        UPSTREAM_DURATION.labels(route=route, stream="false").observe(monotonic() - started)
        try:
            # Usage is optional in the OpenAI schema. Malformed/missing usage must not
            # turn an otherwise valid model response into a gateway failure.
            usage = json.loads(content).get("usage", {})
            for token_type, field in (
                ("prompt", "prompt_tokens"),
                ("completion", "completion_tokens"),
            ):
                TOKENS.labels(type=token_type).inc(int(usage.get(field, 0)))
        except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
            pass
        return Response(content, status_code=upstream.status_code, headers=response_headers)

    return app


"""FastAPI application factory and streaming OpenAI-compatible vLLM proxy.

The gateway deliberately stays thin: vLLM owns scheduling, tokenization, batching,
and model execution. This layer owns API policy, bounded admission, failure mapping,
and request-level telemetry.
"""
