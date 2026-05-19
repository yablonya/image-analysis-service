from fastapi import FastAPI

from app.api.routes import router
from app.core.logging_config import configure_logging

configure_logging()

app = FastAPI(
    title="Image Analysis Service",
    description="Internal service for profile image analysis in the dating app",
    version="0.1.0",
)

app.include_router(router)
