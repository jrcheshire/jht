"""Session-wide test settings: ``JHT_TEST_BACKEND`` (``auto`` / ``jax`` / ``native``)
selects :func:`jht.set_backend` for the run, so the suite can be run on either
implementation of the kernels that have a native CPU version. ``cpu_device``: CPU as the
default device for a test, so the native-kernel modules test the kernels on a GPU host too."""

import os

import jax
import pytest

import jht


def pytest_configure(config):
    backend = os.environ.get("JHT_TEST_BACKEND")
    if backend:
        jht.set_backend(backend)


@pytest.fixture
def cpu_device():
    with jax.default_device(jax.devices("cpu")[0]):
        yield
