"""Ingestion: file parsing and website crawling, both producing ``ParsedDocument``."""

from .loaders import SUPPORTED_EXTENSIONS, load_document
from .web import FirecrawlClient, load_website, validate_url

__all__ = ["SUPPORTED_EXTENSIONS", "load_document", "FirecrawlClient", "load_website", "validate_url"]
