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


def test_make_time_bins():

    tmin = 239557417.
    binsz = 86400. * 30.4375
    for nbin in range(1, 200):
        t = lightcurve._make_time_bins(tmin, tmin + nbin * binsz, binsz)
        assert len(t) == nbin + 1
        assert_allclose(np.diff(t), binsz)

    t = lightcurve._make_time_bins(0., 25., 10.)
    assert_allclose(t, [0., 10., 20., 25.])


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


@pytest.mark.parametrize('component', [{'tmin': 0., 'tmax': 1000.},
                                       {'tmax': 1000.}])
def test_component_tmax_override(tmpdir, monkeypatch, component):

    configs = []

    class GTAnalysisFail(object):

        def __init__(self, config, *args, **kwargs):
            configs.append(copy.deepcopy(config))
            raise RuntimeError('Zero exposure')

    monkeypatch.setattr(gtanalysis, 'GTAnalysis', GTAnalysisFail)
    config = {'selection': {'tmin': 0., 'tmax': 1000.}, 'fileio': {},
              'logging': {}, 'components': [{'selection': component}]}

    lightcurve._process_lc_bin((0, (100., 200.)), 'src', config, '',
                               str(tmpdir), [], None, None, {})
    assert configs[0]['components'][0]['selection']['tmax'] == 200.
