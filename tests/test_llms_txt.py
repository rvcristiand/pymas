"""Checks for `llms.txt` and the example scripts it contains."""
import importlib.util
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / 'docs' / 'llms_examples'


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        'build_llms_txt', ROOT / 'scripts' / 'build_llms_txt.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_llms_txt_is_up_to_date():
    expected = _load_builder().build()
    actual = (ROOT / 'llms.txt').read_text(encoding='utf-8')
    assert actual == expected, (
        'llms.txt is out of date; run python scripts/build_llms_txt.py')


def _run(name):
    return runpy.run_path(str(EXAMPLES / f'{name}.py'))['model']


def test_simple_beam_example():
    model = _run('simple_beam')
    assert model.reactions['A'].fy == pytest.approx(80.0)
    assert model.reactions['B'].fy == pytest.approx(80.0)
    assert max(model.internal_forces['AB'].mz) == pytest.approx(160.0)


def test_portal_frame_example():
    model = _run('portal_frame')
    dead, wind = model.results['dead'], model.results['wind']
    # vertical equilibrium under 25 kN/m on a 6 m beam
    assert sum(r.fy for r in dead.reactions.values()) == pytest.approx(150.0)
    # horizontal equilibrium under the 12 kN wind load
    assert sum(r.fx for r in wind.reactions.values()) == pytest.approx(-12.0)


def test_space_truss_example():
    model = _run('space_truss')
    reactions = model.reactions.values()
    assert sum(r.fz for r in reactions) == pytest.approx(100.0)
    assert sum(r.fx for r in reactions) == pytest.approx(-10.0)
    # the inclined members carry the apex load in compression
    for base in '1234':
        assert model.internal_forces[f'{base}-top'].fx[0] < 0
