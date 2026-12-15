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


@pytest.fixture
def safe_run_timing(monkeypatch):
    """Measure the inner call independently so a scorer must account for the whole run."""
    from tpcp.misc import measure_time

    original = tpcp.Pipeline.safe_run
    elapsed = {}

    def timed_run(self, datapoint):
        with measure_time() as timing:
            result = original(self, datapoint)
        elapsed.update(timing)
        return result

    monkeypatch.setattr(tpcp.Pipeline, "safe_run", timed_run)
    return elapsed
