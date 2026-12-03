"""Build `llms.txt`, a compact reference of pymas for language models.

The file joins a hand-written header (`docs/llms_header.md`), the signatures
and docstrings of the public API, read from the code, and the example scripts
in `docs/llms_examples/`. Run it from anywhere after changing the API:

    python scripts/build_llms_txt.py

`tests/test_llms_txt.py` fails when `llms.txt` is out of date.
"""
import inspect
from pathlib import Path

from pymas import Structure
from pymas.primitives import (Displacement, EndActions, FrameResults,
                              InternalDisplacements, InternalForces,
                              LoadPattern, Reaction, Results)

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / 'docs' / 'llms_header.md'
EXAMPLES = ROOT / 'docs' / 'llms_examples'
OUTPUT = ROOT / 'llms.txt'

# methods documented with their whole docstring
STRUCTURE_METHODS = [
    '__init__', 'add_material', 'add_section', 'add_circular_section',
    'add_rectangular_section', 'add_joint', 'add_frame', 'add_support',
    'add_load_pattern', 'add_joint_point_load', 'add_frame_point_load',
    'add_distributed_load', 'run_analysis', 'export',
]
LOAD_PATTERN_METHODS = [
    'add_joint_point_load', 'add_frame_point_load', 'add_distributed_load',
]

# members documented with their first docstring line only
STRUCTURE_SUMMARY = [
    'displacements', 'reactions', 'end_actions', 'internal_forces',
    'internal_displacements', 'plot_loads', 'plot_deformed', 'plot_diagram',
    'plot_internal_forces', 'plot_internal_displacements',
]

RESULT_CLASSES = [Results, FrameResults, Displacement, Reaction, EndActions,
                  InternalForces, InternalDisplacements]


def _signature(cls, name):
    """Return `name(args)` without `self`."""
    member = getattr(cls, name)
    if isinstance(member, property):
        return name
    params = list(inspect.signature(member).parameters.values())[1:]
    signature = inspect.Signature(params)
    return f"{cls.__name__ if name == '__init__' else name}{signature}"


def _doc(cls, name):
    member = getattr(cls, name)
    if isinstance(member, property):
        member = member.fget
    return inspect.cleandoc(member.__doc__ or '')


def _method_section(cls, prefix, names):
    lines = []
    for name in names:
        shown = '' if name == '__init__' else prefix
        lines.append(f'### `{shown}{_signature(cls, name)}`\n')
        lines.append(_doc(cls, name) + '\n')
    return lines


def _summary_section(cls, prefix, names):
    lines = []
    for name in names:
        first_line = _doc(cls, name).splitlines()[0]
        lines.append(f'- `{prefix}{_signature(cls, name)}`: {first_line}')
    return lines + ['']


def _attributes(cls):
    """Return the `Attributes:` block of a class docstring."""
    doc = inspect.cleandoc(cls.__doc__ or '')
    _, found, attributes = doc.partition('Attributes:')
    if not found:
        return ''
    # stop at the next Google-style section, if any
    block = []
    for line in attributes.splitlines():
        if line and not line.startswith(' ') and line.endswith(':'):
            break
        block.append(line)
    return inspect.cleandoc('\n'.join(block))


def build():
    """Return the content of `llms.txt`."""
    lines = [HEADER.read_text(encoding='utf-8').rstrip() + '\n']

    lines.append('## API: `Structure`\n')
    lines += _method_section(Structure, 'model.', STRUCTURE_METHODS)
    lines.append("Shortcuts to the 'default' load pattern and plots "
                 '(plots need matplotlib):\n')
    lines += _summary_section(Structure, 'model.', STRUCTURE_SUMMARY)

    lines.append('## API: `LoadPattern` (returned by `add_load_pattern`)\n')
    lines += _method_section(LoadPattern, 'pattern.', LOAD_PATTERN_METHODS)

    lines.append('## Results\n')
    lines.append('`model.results[pattern]` is a `Results`; '
                 '`results.frames[frame]` is a `FrameResults`.\n')
    for cls in RESULT_CLASSES:
        lines.append(f'### `{cls.__name__}`\n')
        lines.append(_attributes(cls) + '\n')

    lines.append('## Examples\n')
    for example in sorted(EXAMPLES.glob('*.py')):
        lines.append(f'### {example.stem}\n')
        lines.append('```python')
        lines.append(example.read_text(encoding='utf-8').rstrip())
        lines.append('```\n')

    return '\n'.join(lines).rstrip() + '\n'


if __name__ == '__main__':
    OUTPUT.write_text(build(), encoding='utf-8')
    print(f'wrote {OUTPUT}')
