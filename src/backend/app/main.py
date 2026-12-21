"""Create the FastAPI application."""

from fastapi import FastAPI

from app.lifecycle import lifespan
from app.routes import router

app = FastAPI(title="ViViT Video Analyzer", lifespan=lifespan)
app.include_router(router)
