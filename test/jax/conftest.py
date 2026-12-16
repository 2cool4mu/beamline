import os


def pytest_ignore_collect(collection_path, config):
    """Skip collecting tests in this directory if jax is not available."""
    try:
        import jax
    except ImportError:
        return True
    else:
        # Enable JAX NaN debugging for all tests, unless BEAMLINE_NO_DEBUG_NANS is set.
        # The check copies every jit output to the host, a sync that is costly on GPU.
        if not os.environ.get("BEAMLINE_NO_DEBUG_NANS"):
            jax.config.update("jax_debug_nans", True)
    return False
