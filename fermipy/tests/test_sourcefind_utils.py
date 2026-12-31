# Licensed under a 3-clause BSD style license - see LICENSE.rst
from __future__ import absolute_import, division, print_function
import numpy as np
import pytest
from numpy.testing import assert_allclose
from astropy.coordinates import SkyCoord
from gammapy.maps import WcsNDMap
from fermipy import utils
from fermipy.sourcefind_utils import fit_error_ellipse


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
