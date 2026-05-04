"""Jira attachment-specific helpers.

Generic attachment download and extraction live in `vs_app.integrations.files`.
This module re-exports them for convenience when callers want a single
Jira-namespaced import surface.
"""

from __future__ import annotations

from vs_app.integrations.files.attachment_extraction import (  # noqa: F401
    download_attachment,
    fetch_attachment_content,
)

__all__ = [
    "download_attachment",
    "fetch_attachment_content",
]
