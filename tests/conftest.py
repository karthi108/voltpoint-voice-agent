"""Shared test setup."""
import os

import pytest

from voltpoint_voice_agent.backend import DEMO_STATIONS_ENV, CPMS_STATIONS_ENV

# Tests never depend on the last CPMS sweep (cpms_stations.json): tests of CPMS-only stations pass
# their own file. Set at import, before any test builds the cached default backend.
os.environ[CPMS_STATIONS_ENV] = "off"


@pytest.fixture(autouse=True)
def _demo_stations_default():
    """The agent entrypoint sets VOLTPOINT_DEMO_STATIONS=off for live calls (step 5.2). A test
    that runs the entrypoint in-process must not switch the demo fixtures off for later tests."""
    saved = os.environ.pop(DEMO_STATIONS_ENV, None)
    os.environ[CPMS_STATIONS_ENV] = "off"
    yield
    os.environ.pop(DEMO_STATIONS_ENV, None)
    os.environ[CPMS_STATIONS_ENV] = "off"
    if saved is not None:
        os.environ[DEMO_STATIONS_ENV] = saved
