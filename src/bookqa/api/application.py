"""FastAPI application construction and lifespan resource management."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from bookqa.api.config import APISettings
from bookqa.api.limits import RequestBodyLimitMiddleware, RequestRateLimiter
from bookqa.api.resources import BackendRuntime, initialize_backend
from bookqa.api.routes import router

RuntimeLoader = Callable[[APISettings], BackendRuntime]


def create_app(
    settings: APISettings | None = None,
    runtime_loader: RuntimeLoader = initialize_backend,
) -> FastAPI:
    """Create an API app with injectable settings and startup resource loading."""
    application_settings = settings or APISettings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = application_settings
        application.state.runtime = await asyncio.to_thread(
            runtime_loader,
            application_settings,
        )
        application.state.inference_semaphore = asyncio.Semaphore(
            application_settings.max_concurrent_requests
        )
        application.state.rate_limiter = RequestRateLimiter(
            application_settings.max_requests_per_minute
        )
        yield

    application = FastAPI(
        title="BookQA API",
        description=(
            "Authenticated question answering over the locally indexed AI Engineering book."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    application.include_router(router)
    application.add_middleware(
        RequestBodyLimitMiddleware,
        max_body_bytes=application_settings.max_request_body_bytes,
    )
    return application
