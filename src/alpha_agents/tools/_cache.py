"""Disk cache for external API responses.

Keeps demo notebooks reproducible and keeps rate limits at bay. Files live
under `ALPHA_AGENTS_CACHE_DIR` (default `./data/cache`) as JSON blobs keyed
by a hash of the function name + arguments.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any, TypeVar

from alpha_agents.settings import settings

T = TypeVar("T")


def _cache_path(namespace: str, key: str) -> Path:
    root = settings.alpha_agents_cache_dir / namespace
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{key}.json"


def _make_key(*args: Any, **kwargs: Any) -> str:
    payload = json.dumps({"args": args, "kwargs": kwargs}, default=str, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def disk_cache(namespace: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator: JSON-cache a function's return value to disk.

    Only the return value must be JSON-serializable; for non-trivial returns
    prefer converting to dict before returning.
    """

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            use_cache = kwargs.pop("_cache", True)
            key = _make_key(*args, **kwargs)
            path = _cache_path(namespace, key)
            if use_cache and path.exists():
                return json.loads(path.read_text())  # type: ignore[no-any-return]
            result = fn(*args, **kwargs)
            try:
                path.write_text(json.dumps(result, default=str))
            except TypeError:
                pass  # non-serializable — silently skip caching
            return result

        return wrapper

    return decorator
