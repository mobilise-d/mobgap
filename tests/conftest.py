import matplotlib
import pytest
import tpcp

# This is needed to avoid plots to open
matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _ensure_tpcp_runtime_safety_checks():
    """Keep tpcp runtime safety checks enabled for unit tests even if an example disables them."""
    tpcp.set_config(runtime_safety_checks=True)
    yield
    tpcp.set_config(runtime_safety_checks=True)
