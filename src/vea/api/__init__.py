"""FastAPI REST and SSE server for Video Expression Analyzer."""

from vea.api.app import app, create_app

__all__ = ["app", "create_app"]
