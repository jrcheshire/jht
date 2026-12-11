"""Session-wide test settings: ``JHT_TEST_BACKEND`` (``auto`` / ``jax`` / ``native``)
selects :func:`jht.set_backend` for the run, so the suite can be run on either
implementation of the kernels that have a native CPU version."""

import os

import jht


def pytest_configure(config):
    backend = os.environ.get("JHT_TEST_BACKEND")
    if backend:
        jht.set_backend(backend)
