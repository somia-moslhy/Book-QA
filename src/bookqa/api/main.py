"""Uvicorn entry point for the BookQA API."""

from bookqa.api.application import create_app

app = create_app()
