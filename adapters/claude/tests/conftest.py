# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Shared fixtures for the Claude adapter tests."""
from __future__ import annotations

from collections.abc import Iterator

import pytest
from agentic_context.auth import _clear_shared_caches


@pytest.fixture(autouse=True)
def _clear_caches() -> Iterator[None]:
    """Process-wide token / leg-1 caches never carry over between tests."""
    _clear_shared_caches()
    yield
    _clear_shared_caches()
