# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Check that every fermipy module can be imported.

Many modules (diffuse, jobs, scripts, stack) are not exercised by any other
test, and an import error in them goes unnoticed until a user or the
documentation build hits it (see #692).

Modules that need ROOT are skipped when it is not installed.  Fermitools
modules are skipped when Fermitools is not installed, unless
``FERMIPY_MOCK_FERMITOOLS`` is set: then they are replaced by mocks, as in
``docs/conf.py``, and every module must import.  This reproduces the
ReadTheDocs build, where autodoc imports each module in this way.
"""
from __future__ import absolute_import, division, print_function
import importlib
import os
import sys
from pathlib import Path
from unittest import mock
import pytest
import fermipy

# Keep in sync with MOCK_MODULES in docs/conf.py
FERMITOOLS_MODULES = ['pyLikelihood', 'GtApp', 'BinnedAnalysis', 'SrcModel',
                      'AnalysisBase', 'LikelihoodState', 'pyIrfLoader',
                      'SummedLikelihood', 'FluxDensity']

OPTIONAL_MODULES = ['ROOT']

MOCK_FERMITOOLS = bool(os.environ.get('FERMIPY_MOCK_FERMITOOLS'))


def _in_package(path, root):
    """True if every directory from ``root`` to ``path`` is a package.

    This leaves out scripts in data directories, e.g.
    ``fermipy/data/make_model_defaults.py``, which rewrites ``models.yaml``
    when it is imported.
    """
    parent = path.parent
    while True:
        if not (parent / '__init__.py').is_file():
            return False
        if parent == root:
            return True
        parent = parent.parent


def _module_names():
    """Names of all fermipy modules, found without importing them."""
    root = Path(fermipy.__file__).parent
    names = []
    for path in sorted(root.rglob('*.py')):
        parts = path.relative_to(root.parent).with_suffix('').parts
        if 'tests' in parts or not _in_package(path, root):
            continue
        if parts[-1] == '__init__':
            parts = parts[:-1]
        names.append('.'.join(parts))
    return names


@pytest.mark.parametrize('name', _module_names())
def test_import(name, monkeypatch):
    if MOCK_FERMITOOLS:
        for mod in FERMITOOLS_MODULES:
            monkeypatch.setitem(sys.modules, mod, mock.MagicMock())

    try:
        importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name in OPTIONAL_MODULES:
            pytest.skip('%s is not installed' % e.name)
        if e.name in FERMITOOLS_MODULES and not MOCK_FERMITOOLS:
            pytest.skip('Fermitools is not installed')
        raise
