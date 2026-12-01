import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterable
from collections.abc import AsyncIterator
from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Coroutine
from collections.abc import Iterable
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter
from fastapi import Depends
from fastapi import FastAPI
from fastapi import File
from fastapi import Request
from fastapi import UploadFile
from fastapi.responses import JSONResponse
from fastapi.responses import Response
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute
from opentelemetry import context as otel_context
from opentelemetry import propagate
from opentelemetry import trace
from starlette.concurrency import iterate_in_threadpool
from starlette.types import ASGIApp
from starlette.types import Message
from starlette.types import Receive
from starlette.types import Scope
from starlette.types import Send

from .loader import HookLoader
from .loader import HookName
from .model_adapter import ModelAdapter
from .model_metadata import ModelMetadata
from .model_metadata import TargetType
from .prediction_data import PredictionDataReporter
from .prediction_data import chat_prompt_text
from .prediction_data import start_data_reporter
from .prediction_stats import PredictionStatsReporter
from .prediction_stats import start_reporter
from .responses import responses_prompt_text
from .runtime_parameters import RuntimeParameters
from .schemas import CapabilitiesResponse
from .schemas import HealthResponse
from .schemas import InfoResponse
from .schemas import OpenAIChatCompletionRequest
from .schemas import OpenAIChatCompletionResponse
from .schemas import PredictionResponse
from .settings import Settings
from .settings import load_settings
from .telemetry import OTELProviders
from .telemetry import setup_otel
from .validation import ApiError
from .validation import InternalServerError
from .validation import NotFoundError
from .validation import NotImplementedApiError
from .validation import UnprocessableEntityError
from .validation import format_prediction_response
from .validation import parse_content_type
from .validation import read_csv_or_raise
from .validation import read_structured_payload
from .validation import resolve_incoming_unstructured_data
from .validation import resolve_outgoing_unstructured_data
from .validation import target_type_is_unstructured

logger = logging.getLogger("fastrag.server")


def _ensure_hook_available(
    model_adapter: ModelAdapter,
    hook_name: HookName,
) -> None:
    if not model_adapter.hooks.has(hook_name):
        raise NotImplementedApiError(detail=f"{hook_name.value} hook not implemented.")


URL_PREFIX = os.environ.get("URL_PREFIX", "").rstrip("/")

# DRUM stamps its version on every response, and DataRobot's predictions gateway reads it
# to decide whether the model reports its own chat monitoring: a version at or below the
# gateway's PREDICTIONS_GATEWAY_DRUM_MONITORING_UNTIL (1.17.12 by default) means "the model
# reports it". With no header the gateway assumes any 5xx went unreported and files a record
# of its own that carries one prediction
DRUM_VERSION = os.environ.get("FASTRAG_DRUM_VERSION", "1.17.12")
DRUM_VERSION_HEADER_NAME = b"x-drum-version"
STREAM_FAILED_STATE_KEY = "fastrag_stream_failed"
STREAM_ERROR_MESSAGE = "Chat completion stream failed."
RESPONSES_STREAM_ERROR_MESSAGE = "Responses stream failed."
DATAROBOT_ASSOCIATION_ID_KEY = "datarobot_association_id"


class TracedRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        route_handler = super().get_route_handler()
        if self.path in {f"{URL_PREFIX}/", f"{URL_PREFIX}/ping/", f"{URL_PREFIX}/health/"}:
            return route_handler

        tracer = trace.get_tracer("fastrag.server")

        async def traced_route_handler(request: Request) -> Response:
            span_name = f"handler {request.method} {self.path}"
            with tracer.start_as_current_span(span_name) as span:
                span.set_attribute("http.method", request.method)
                span.set_attribute("http.route", self.path)
                return await route_handler(request)

        return traced_route_handler


class PredictionStatsMiddleware:
    """Report one record per chat completion, timed until the last response body chunk.

    Matches on the route endpoint rather than URL path so ``URL_PREFIX`` / proxy
    ``root_path`` do not miss counts.
    """

    def __init__(
        self, app: ASGIApp, endpoints: frozenset[Callable[..., Any]] | None = None
    ) -> None:
        self._app = app
        self._endpoints = REPORTED_ENDPOINTS if endpoints is None else endpoints

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        state_holder = scope.get("app")
        reporter: PredictionStatsReporter | None = getattr(
            getattr(state_holder, "state", None), "prediction_stats", None
        )
        if reporter is None:
            await self._app(scope, receive, send)
            return

        started = time.perf_counter()
        status = 500
        reported = False

        def report(final_status: int) -> None:
            nonlocal reported
            if reported or scope.get("endpoint") not in self._endpoints:
                return
            reported = True
            if scope.get("state", {}).get(STREAM_FAILED_STATE_KEY):
                # The 200 is already on the wire; the stream failed after it.
                final_status = 500
            if 300 <= final_status < 400:
                return
            reporter.report(
                num_predictions=0 if final_status >= 400 else 1,
                execution_time_ms=(time.perf_counter() - started) * 1000,
                user_error=400 <= final_status < 500,
                system_error=final_status >= 500,
            )

        async def send_and_report(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
                message["headers"] = [
                    *(
                        header
                        for header in message.get("headers", [])
                        if header[0].lower() != DRUM_VERSION_HEADER_NAME
                    ),
                    (DRUM_VERSION_HEADER_NAME, DRUM_VERSION.encode()),
                ]
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                report(status)

        try:
            await self._app(scope, receive, send_and_report)
        except Exception:
            report(500)
            raise


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = load_settings()
    app.state.settings = settings

    otel_providers: OTELProviders | None = setup_otel(app, settings)
    app.state.model_metadata = ModelMetadata.for_server(
        settings.code_dir, settings.runtime_params_file
    )

    hook_loader = HookLoader(settings.code_dir, max_workers=settings.thread_pool_workers)
    model_adapter = await hook_loader.load()
    app.state.model_adapter = model_adapter

    prediction_stats: PredictionStatsReporter | None = await start_reporter()
    app.state.prediction_stats = prediction_stats
    prediction_data: PredictionDataReporter | None = await start_data_reporter()
    app.state.prediction_data = prediction_data

    try:
        yield
    finally:
        model_adapter.shutdown()
        if prediction_stats is not None:
            await prediction_stats.aclose()
        if prediction_data is not None:
            await prediction_data.aclose()
        if otel_providers is not None:
            otel_providers.trace_provider.shutdown()
            otel_providers.metric_provider.shutdown()
            otel_providers.logger_provider.shutdown()


router = APIRouter(prefix=URL_PREFIX, route_class=TracedRoute)


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_model_metadata(request: Request) -> ModelMetadata:
    model_metadata: ModelMetadata = request.app.state.model_metadata
    return model_metadata


def get_model_adapter(request: Request) -> ModelAdapter:
    model_adapter: ModelAdapter = request.app.state.model_adapter
    return model_adapter


@router.get("/", response_model=HealthResponse)
@router.get("/ping/", response_model=HealthResponse)
@router.get("/health/", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(message="ok")


@router.get("/info/", response_model=InfoResponse)
async def info(
    settings: Settings = Depends(get_settings),
    model_metadata: ModelMetadata = Depends(get_model_metadata),
    model_adapter: ModelAdapter = Depends(get_model_adapter),
) -> InfoResponse:
    return InfoResponse(
        server="fastrag",
        status="ok",
        model_loaded=model_adapter.model is not None,
        code_dir=settings.code_dir,
        target_type=model_metadata.target_type,
        positive_class_label=model_metadata.inference_model.positive_class_label,
        negative_class_label=model_metadata.inference_model.negative_class_label,
        class_labels=model_metadata.inference_model.class_labels,
    )


@router.post("/predict/", response_model=PredictionResponse)
@router.post("/predictions/", response_model=PredictionResponse)
@router.post("/invocations", response_model=PredictionResponse)
async def predict(
    request: Request,
    X: UploadFile = File(None),
    model_adapter: ModelAdapter = Depends(get_model_adapter),
    model_metadata: ModelMetadata = Depends(get_model_metadata),
) -> PredictionResponse:
    content, _ = await read_structured_payload(request, X)
    df = read_csv_or_raise(content)

    _ensure_hook_available(model_adapter, HookName.SCORE)

    kwargs = {
        "positive_class_label": model_metadata.inference_model.positive_class_label,
        "negative_class_label": model_metadata.inference_model.negative_class_label,
        "class_labels": model_metadata.inference_model.class_labels,
        "target_type": model_metadata.target_type,
        "target_name": model_metadata.inference_model.target_name,
        "headers": request.headers,
    }

    predictions = await _await_or_api_error(
        model_adapter.score(df, **kwargs),
        detail="Prediction failed.",
        log_message="Prediction failed.",
    )
    try:
        return format_prediction_response(predictions, model_metadata)
    except ValueError as exc:
        raise UnprocessableEntityError(
            detail=str(exc),
            log_message="Prediction output validation failed.",
        ) from exc


@router.post(
    "/chat/completions",
    response_model=OpenAIChatCompletionResponse,
    response_model_exclude_none=True,
)
@router.post(
    "/v1/chat/completions",
    response_model=OpenAIChatCompletionResponse,
    response_model_exclude_none=True,
)
async def chat_completions(
    request: Request,
    body: OpenAIChatCompletionRequest,
    model_adapter: ModelAdapter = Depends(get_model_adapter),
    model_metadata: ModelMetadata = Depends(get_model_metadata),
) -> Any:
    _ensure_hook_available(model_adapter, HookName.CHAT)

    target_type = model_metadata.target_type
    # Headers are case-insensitive
    kwargs = {"target_type": target_type, "headers": request.headers}

    completion_create_params = body.model_dump(exclude_none=True)
    association_id = str(completion_create_params.get(DATAROBOT_ASSOCIATION_ID_KEY) or uuid.uuid4())

    response = await _await_or_api_error(
        model_adapter.chat(completion_create_params, association_id=association_id, **kwargs),
        detail="Chat completion failed.",
        log_message="Chat completion failed.",
    )
    reporter: PredictionDataReporter | None = getattr(request.app.state, "prediction_data", None)
    on_complete = None
    if reporter is not None:
        prompt = chat_prompt_text(completion_create_params)

        def on_complete(response_text: str | None) -> None:
            reporter.report(prompt=prompt, response=response_text, association_id=association_id)

    return _format_chat_response(response, request, association_id, on_complete)


@router.post("/responses")
@router.post("/v1/responses")
async def create_response(
    request: Request,
    body: dict[str, Any],
    model_adapter: ModelAdapter = Depends(get_model_adapter),
    model_metadata: ModelMetadata = Depends(get_model_metadata),
) -> Any:
    """OpenAI Responses API: the body goes to the `responses` hook as is."""
    _ensure_hook_available(model_adapter, HookName.RESPONSES)

    kwargs = {"target_type": model_metadata.target_type, "headers": request.headers}
    association_id = str(uuid.uuid4())

    response = await _await_or_api_error(
        model_adapter.responses(body, association_id=association_id, **kwargs),
        detail="Responses request failed.",
        log_message="Responses request failed.",
    )
    reporter: PredictionDataReporter | None = getattr(request.app.state, "prediction_data", None)
    on_complete = None
    if reporter is not None:
        prompt = responses_prompt_text(body)

        def on_complete(response_text: str) -> None:
            reporter.report(prompt=prompt, response=response_text, association_id=association_id)

    return _format_responses_response(response, request, on_complete)


@router.post("/predictUnstructured/")
@router.post("/predictionsUnstructured/")
async def predict_unstructured(
    request: Request,
    model_adapter: ModelAdapter = Depends(get_model_adapter),
    model_metadata: ModelMetadata = Depends(get_model_metadata),
) -> Response:
    target_type = model_metadata.target_type
    if not target_type_is_unstructured(target_type):
        raise UnprocessableEntityError(
            detail=(
                f"This model has target type {target_type}, "
                "use either /predict/ or /predictions/ endpoint."
            ),
        )

    _ensure_hook_available(model_adapter, HookName.SCORE_UNSTRUCTURED)

    raw_body = await request.body()
    mimetype, charset = parse_content_type(request.headers.get("content-type"))
    data, mimetype, charset = resolve_incoming_unstructured_data(raw_body, mimetype, charset)

    kwargs: dict[str, Any] = {
        "mimetype": mimetype,
        "query": dict(request.query_params),
        "headers": dict(request.headers),
    }
    if charset is not None:
        kwargs["charset"] = charset

    result = await _await_or_api_error(
        model_adapter.score_unstructured(data, **kwargs),
        detail="Prediction failed.",
        log_message="Unstructured prediction failed.",
    )

    response_data, response_mimetype, response_charset = resolve_outgoing_unstructured_data(result)

    response = Response(response_data)
    if response_mimetype is not None:
        content_type = response_mimetype
        if response_charset is not None:
            content_type += f"; charset={response_charset}"
        response.headers["Content-Type"] = content_type

    return response


REPORTED_ENDPOINTS = frozenset({chat_completions, create_response})


@router.get("/capabilities/", response_model=CapabilitiesResponse)
async def capabilities(
    model_adapter: ModelAdapter = Depends(get_model_adapter),
) -> CapabilitiesResponse:
    supports_chat = model_adapter.hooks.has(HookName.CHAT)
    return CapabilitiesResponse(
        supported_payload_formats={"text/csv": "1.0"},
        supported_methods={"chat": supports_chat},
    )


@router.get("/models")
@router.get("/v1/models")
async def get_supported_llm_models(
    model_adapter: ModelAdapter = Depends(get_model_adapter),
    model_metadata: ModelMetadata = Depends(get_model_metadata),
) -> Any:
    target_type = model_metadata.target_type
    if target_type not in (TargetType.TEXT_GENERATION, TargetType.AGENTIC_WORKFLOW):
        raise NotFoundError(
            detail=(
                "get_supported_llm_models is supported only for TextGen and AgenticWorkflow models"
            ),
        )
    if not model_adapter.hooks.has(HookName.GET_SUPPORTED_LLM_MODELS):
        return _llm_id_models_list()
    models = await _await_or_api_error(
        model_adapter.get_supported_llm_models(),
        detail="Models endpoint failed.",
        log_message="Models endpoint failed.",
    )
    return _models_list(models)


def _models_list(models: Any) -> dict[str, Any]:
    """Return the hook's models (a list, a page or a dict with `data`) as an OpenAI models list."""
    models = _to_jsonable(models)
    if isinstance(models, dict) and "data" in models:
        return {**models, "object": "list"}
    if not isinstance(models, Iterable) or isinstance(models, (str, bytes, dict)):
        raise InternalServerError(
            detail="Models endpoint failed.",
            log_message=(
                f"get_supported_llm_models returned an unsupported {type(models).__name__}."
            ),
        )
    return {"object": "list", "data": [_to_jsonable(model) for model in models]}


def _llm_id_models_list() -> dict[str, Any]:
    """Models list without a hook: the `LLM_ID` runtime parameter, else empty (as DRUM).

    A null or empty `LLM_ID` gives an empty list. A malformed `LLM_ID` value raises,
    so a broken deployment config is not hidden.
    """
    data = []
    llm_id = RuntimeParameters.get("LLM_ID") if RuntimeParameters.has("LLM_ID") else None
    if isinstance(llm_id, str) and llm_id:
        data.append(
            {
                "id": llm_id,
                "object": "model",
                "created": 1735689600,  # 2025-01-01
                "owned_by": "DataRobot",
            }
        )
    return {"object": "list", "data": data}


def _format_chat_response(
    response: Any,
    request: Request | None = None,
    association_id: str | None = None,
    on_complete: Callable[[str | None], None] | None = None,
) -> Any:
    """Serialize a chat response; ``on_complete`` gets the response text once it is all sent."""

    def mark_stream_failed() -> None:
        if request is not None:
            request.scope.setdefault("state", {})[STREAM_FAILED_STATE_KEY] = True

    if _is_async_streaming_response(response):
        return StreamingResponse(
            _astream_openai_chunks(response, mark_stream_failed, association_id, on_complete),
            media_type="text/event-stream",
        )
    if _is_streaming_response(response):
        return StreamingResponse(
            _stream_openai_chunks(response, mark_stream_failed, association_id, on_complete),
            media_type="text/event-stream",
        )
    payload = _with_association_id(_to_jsonable(response), association_id)
    if on_complete is not None:
        on_complete(_choice_text(payload, "message"))
    return payload


def _format_responses_response(
    response: Any,
    request: Request,
    on_complete: Callable[[str], None] | None = None,
) -> Any:
    """Serialize a `responses` hook result; ``on_complete`` gets the output text once sent."""
    if isinstance(response, dict) or getattr(response, "object", None) == "response":
        payload = _chunk_payload(response, None)
        if on_complete is not None:
            on_complete(_response_output_text(payload))
        return payload
    events = response if hasattr(response, "__aiter__") else iterate_in_threadpool(iter(response))
    return StreamingResponse(
        _stream_response_events(events, request, on_complete), media_type="text/event-stream"
    )


async def _stream_response_events(
    events: AsyncIterable[Any],
    request: Request,
    on_complete: Callable[[str], None] | None = None,
) -> AsyncIterator[str]:
    parts: list[str] = []
    try:
        async for event in events:
            payload = _chunk_payload(event, None)
            if payload.get("type") == "response.output_text.delta":
                parts.append(str(payload.get("delta", "")))
            yield f"event: {payload.get('type')}\ndata: {json.dumps(payload)}\n\n"
    except Exception:
        logger.exception("Responses stream failed mid-stream.")
        request.scope.setdefault("state", {})[STREAM_FAILED_STATE_KEY] = True
        # The 200 status is already sent, so the failure has to be reported in-band.
        error = {"type": "error", "code": "server_error", "message": RESPONSES_STREAM_ERROR_MESSAGE}
        yield f"event: error\ndata: {json.dumps(error)}\n\n"
    else:
        if on_complete is not None:
            on_complete("".join(parts))


def _response_output_text(payload: Any) -> str:
    """Return the concatenated ``output_text`` parts of a serialized response object."""
    texts = []
    for item in payload.get("output") or []:
        for part in item.get("content") or []:
            if part.get("type") == "output_text":
                texts.append(str(part.get("text", "")))
    return "".join(texts)


def _choice_text(payload: Any, key: str) -> str | None:
    """Return ``choices[0][key]["content"]`` of a serialized response or chunk, if it is text."""
    try:
        content = payload["choices"][0][key]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return content if isinstance(content, str) else None


def _with_association_id(payload: Any, association_id: str | None) -> Any:
    if association_id is not None and isinstance(payload, dict):
        return {**payload, DATAROBOT_ASSOCIATION_ID_KEY: association_id}
    return payload


def _is_non_streaming(response: Any) -> bool:
    if isinstance(response, (dict, str, bytes)):
        return True
    return getattr(response, "object", None) == "chat.completion"


def _is_async_streaming_response(response: Any) -> bool:
    if _is_non_streaming(response):
        return False
    return hasattr(response, "__aiter__")


def _is_streaming_response(response: Any) -> bool:
    if _is_non_streaming(response):
        return False
    return hasattr(response, "__iter__")


def _to_jsonable(response: Any) -> Any:
    for method_name in ("model_dump", "dict", "to_dict"):
        if method := getattr(response, method_name, None):
            return method()
    return response


def _stream_error_event() -> str:
    # The 200 status is already sent, so the failure has to be reported in-band.
    # Generic message: the real cause is only logged, as for non-streaming errors.
    error = {"error": {"message": STREAM_ERROR_MESSAGE, "type": "server_error", "code": None}}
    return f"data: {json.dumps(error)}\n\n"


def _stream_openai_chunks(
    stream: Iterable[Any],
    on_error: Callable[[], None] | None = None,
    association_id: str | None = None,
    on_complete: Callable[[str | None], None] | None = None,
) -> Iterator[str]:
    parts: list[str] = []
    try:
        for chunk in stream:
            payload = _chunk_payload(chunk, association_id)
            if on_complete is not None and (text := _choice_text(payload, "delta")):
                parts.append(text)
            yield from _format_chunk_as_sse_lines(payload)
    except Exception:
        logger.exception("Chat completion stream failed mid-stream.")
        if on_error is not None:
            on_error()
        yield _stream_error_event()
    else:
        if on_complete is not None:
            on_complete("".join(parts))

    yield "data: [DONE]\n\n"


async def _astream_openai_chunks(
    stream: AsyncIterable[Any],
    on_error: Callable[[], None] | None = None,
    association_id: str | None = None,
    on_complete: Callable[[str | None], None] | None = None,
) -> AsyncIterator[str]:
    parts: list[str] = []
    try:
        async for chunk in stream:
            payload = _chunk_payload(chunk, association_id)
            if on_complete is not None and (text := _choice_text(payload, "delta")):
                parts.append(text)
            for line in _format_chunk_as_sse_lines(payload):
                yield line
    except Exception:
        logger.exception("Chat completion stream failed mid-stream.")
        if on_error is not None:
            on_error()
        yield _stream_error_event()
    else:
        if on_complete is not None:
            on_complete("".join(parts))

    yield "data: [DONE]\n\n"


def _chunk_payload(chunk: Any, association_id: str | None) -> Any:
    payload = chunk.to_dict(mode="json") if hasattr(chunk, "to_dict") else _to_jsonable(chunk)
    return _with_association_id(payload, association_id)


def _format_chunk_as_sse_lines(payload: Any) -> list[str]:
    chunk_json = json.dumps(payload)
    lines = [f"data: {line}\n" for line in chunk_json.splitlines()]
    lines.append("\n")
    return lines


async def attach_trace_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    if request.url.path in {f"{URL_PREFIX}/", f"{URL_PREFIX}/ping/", f"{URL_PREFIX}/health/"}:
        return await call_next(request)

    incoming_context = propagate.extract(request.headers)
    token = otel_context.attach(incoming_context)
    try:
        return await call_next(request)
    finally:
        otel_context.detach(token)


async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
    if exc.log_message:
        logger.error(exc.log_message, exc_info=exc.__cause__ or exc)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server error", exc_info=exc)
    response = JSONResponse(status_code=500, content={"detail": "Internal server error."})
    # This response is built by ServerErrorMiddleware, outside PredictionStatsMiddleware,
    # so it has to be stamped here for the gateway to leave the record to us.
    if getattr(request.app.state, "prediction_stats", None) is not None:
        response.headers[DRUM_VERSION_HEADER_NAME.decode()] = DRUM_VERSION
    return response


async def _await_or_api_error(awaitable: Awaitable[Any], detail: str, log_message: str) -> Any:
    try:
        return await awaitable
    except ApiError:
        raise
    except Exception as exc:
        raise InternalServerError(detail=detail, log_message=log_message) from exc


def main() -> FastAPI:
    app = FastAPI(
        title="fastrag",
        description="",
        version="0.0.1",
        terms_of_service="https://www.datarobot.com/terms-of-service/",
        contact={
            "name": "DataRobot, Inc.",
            "url": "https://www.datarobot.com/contact-us/",
            "email": "support@datarobot.com",
        },
        lifespan=lifespan,
    )

    app.exception_handler(ApiError)(handle_api_error)
    app.exception_handler(Exception)(handle_unexpected_error)
    app.middleware("http")(attach_trace_context)
    app.add_middleware(PredictionStatsMiddleware)
    app.include_router(router)
    return app


app = main()
