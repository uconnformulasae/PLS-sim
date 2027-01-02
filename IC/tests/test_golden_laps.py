"""Golden laps (roadmap F05): a change that moves a reference lap time fails here (and in CI).

The values are in tests/golden/golden_laps.json (see fsae_vd/golden.py). If the change is intended - a model
fix, a car change - accept the new values with ``python tools/checks/golden_laps.py --update`` and say in the commit
message which laps moved and why."""
import pytest

pytest.importorskip("casadi")

from fsae_vd import golden as G


@pytest.fixture(scope="module")
def study():
    return G.golden_study()


@pytest.fixture(scope="module")
def gold():
    g = G.load()
    if not g:
        pytest.fail(f"no golden laps in {G.GOLDEN_FILE} - run tools/checks/golden_laps.py --update")
    return g


@pytest.mark.parametrize("name", G.FAST)
def test_golden_lap(study, gold, name):
    msg = G.check(name, G.compute(study, name), gold)
    assert msg is None, msg


@pytest.mark.slow
@pytest.mark.parametrize("name", G.SLOW)
def test_golden_lap_slow(study, gold, name):
    msg = G.check(name, G.compute(study, name), gold)
    assert msg is None, msg
