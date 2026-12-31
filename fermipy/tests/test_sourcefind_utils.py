# Licensed under a 3-clause BSD style license - see LICENSE.rst
from __future__ import absolute_import, division, print_function
import numpy as np
import pytest
from numpy.testing import assert_allclose
from astropy.coordinates import SkyCoord
from gammapy.maps import WcsNDMap
from fermipy import utils
from fermipy.sourcefind_utils import fit_error_ellipse
from fermipy.tests.utils import requires_dependency


def make_tsmap(npix, sigma, ts=25.0, binsz=0.02, x0=0.0, y0=0.0):
    """TS map of a source with a circular gaussian position likelihood.
    ``sigma``, ``x0`` and ``y0`` are in pixels."""
    m = WcsNDMap.create(npix=npix, binsz=binsz, frame='icrs',
                        skydir=SkyCoord(10.0, 0.0, unit='deg'), dtype='float64')
    x = np.arange(npix[0]) - (npix[0] - 1) / 2. - x0
    y = np.arange(npix[1]) - (npix[1] - 1) / 2. - y0
    m.data = ts - (x[None, :]**2 + y[:, None]**2) / sigma**2
    return m


def test_poly_to_parabola():

    x0, sigma, y0 = utils.poly_to_parabola(np.array([1.0, 6.0, -3.0]))
    assert_allclose(x0, 1.0)
    assert_allclose(y0, 4.0)
    assert_allclose(sigma, np.sqrt(1. / 6.))


@pytest.mark.parametrize('sigma', [2.0, 8.0, 15.0])
def test_fit_error_ellipse_wide_peak(sigma):

    m = make_tsmap((41, 41), sigma, x0=0.3, y0=-0.2)
    o = fit_error_ellipse(m, dpix=2)
    assert o['fit_success']
    assert_allclose(o['pos_err'], 0.02 * sigma, rtol=0.02)
    assert_allclose(o['zoffset'], 25.0, rtol=1E-3)


def test_fit_error_ellipse_failed_fit_asymmetric_map(monkeypatch):

    # The fallback for failed fits must not mix up the map axes
    fit_parabola = utils.fit_parabola

    def fit_fail(*args, **kwargs):
        o = fit_parabola(*args, **kwargs)
        o['fit_success'] = False
        return o

    monkeypatch.setattr(utils, 'fit_parabola', fit_fail)

    m = make_tsmap((22, 21), 4.0, x0=10.4)
    o = fit_error_ellipse(m, dpix=2)
    assert not o['fit_success']
    assert o['xpix'] == 21

    m = make_tsmap((41, 41), 4.0, x0=10., y0=-3.)
    o = fit_error_ellipse(m, dpix=2)
    assert_allclose(o['pos_err'], 0.02 * 4.0, rtol=0.1)


@requires_dependency('Fermi ST')
def test_scan_position_float64(monkeypatch):
    import logging
    from types import SimpleNamespace
    import fermipy.sourcefind as sf

    class DummyState(object):
        def __init__(self, like):
            pass

        def restore(self):
            pass

    monkeypatch.setattr(sf, 'LikelihoodState', DummyState)
    monkeypatch.setattr(sf, 'use_pylike_srcmap_workaround', lambda logger: False)

    skydir = SkyCoord(10.0, 0.0, unit='deg')
    base_map = WcsNDMap.create(npix=21, binsz=0.1, frame='icrs', skydir=skydir)

    class DummySourceFind(sf.SourceFind):
        def __init__(self, offset):
            self.offset = offset
            self.like = None
            self.logger = logging.getLogger('test_scan_position')
            self.geom = base_map.geom
            self.zeroed = False
            self.pos = (10.0, 0.0)
            src = SimpleNamespace(skydir=skydir,
                                  spatial_pars={'ra': 10.0, 'dec': 0.0})

            class DummyROI(dict):
                def copy_source(self, name):
                    return self[name]

            self.roi = DummyROI({'src': src})

        def zero_source(self, name, **kwargs):
            self.zeroed = True

        def unzero_source(self, name, **kwargs):
            self.zeroed = False

        def free_norm(self, name, **kwargs):
            pass

        def set_source_morphology(self, name, spatial_pars=None, **kwargs):
            self.pos = (spatial_pars['ra'], spatial_pars['dec'])

        def _fit(self, **kwargs):
            if self.zeroed:
                return {'loglike': self.offset}
            dra = self.pos[0] - 10.0
            ddec = self.pos[1] - 0.0
            dlnl = 12.5 - 0.5 * (dra**2 + ddec**2) / 0.04**2
            return {'loglike': self.offset + dlnl}

        def _clear_srcmap_cache(self):
            pass

    ts0, _ = DummySourceFind(0.0)._scan_position(
        'src', skydir=skydir, scan_cdelt=0.02, nstep=5)
    ts_off, _ = DummySourceFind(-2.0E7)._scan_position(
        'src', skydir=skydir, scan_cdelt=0.02, nstep=5)

    assert ts_off.data.dtype == np.float64
    assert_allclose(ts_off.data, ts0.data, atol=1E-6)
