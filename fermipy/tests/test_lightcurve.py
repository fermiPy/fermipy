# Licensed under a 3-clause BSD style license - see LICENSE.rst
from __future__ import absolute_import, division, print_function
import os
import copy
import numpy as np
import pytest
from numpy.testing import assert_allclose
from fermipy.tests.utils import requires_dependency

try:
    from fermipy import gtanalysis, lightcurve
except ImportError:
    pass

pytestmark = requires_dependency('Fermi ST')


def test_failed_bin_returns_config(tmpdir, monkeypatch):

    class GTAnalysisFail(object):

        def __init__(self, config, *args, **kwargs):
            raise RuntimeError('Zero exposure')

    monkeypatch.setattr(gtanalysis, 'GTAnalysis', GTAnalysisFail)
    config = {'selection': {'tmin': 0., 'tmax': 1000.}, 'fileio': {},
              'logging': {}, 'components': [{'selection': {'tmin': 0., 'tmax': 1000.}}]}

    o = lightcurve._process_lc_bin((0, (100., 200.)), 'src', config, '',
                                   str(tmpdir), [], None, None, {})
    assert o['fit_success'] is False
    # Needed to delete the output of the bin
    assert os.path.isdir(o['config']['fileio']['outdir'])
