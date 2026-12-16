# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""SharedBackendState in shared memory."""

from __future__ import annotations

from appinfra.runtime import process_context

from llm_infer.serving.admin.state import BackendState, SharedBackendState


def test_shared_state_starts_initializing() -> None:
    assert SharedBackendState(process_context()).get() == BackendState.INITIALIZING
