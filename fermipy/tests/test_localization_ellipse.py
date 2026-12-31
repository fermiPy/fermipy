# Licensed under a 3-clause BSD style license - see LICENSE.rst
from __future__ import absolute_import, division, print_function
import numpy as np
import pytest
from numpy.testing import assert_allclose
from astropy.coordinates import SkyCoord
import astropy.units as u
from gammapy.maps import WcsNDMap
from fermipy.sourcefind_utils import fit_error_ellipse


@pytest.mark.parametrize('frame', ['icrs', 'galactic'])
@pytest.mark.parametrize('pos_angle', [10., 75., 120.])
def test_ellipse_position_angle(frame, pos_angle):

    skydir = SkyCoord(83.0, 22.0, unit='deg')
    m = WcsNDMap.create(npix=21, binsz=0.02, frame=frame, skydir=skydir,
                        proj='AIT', dtype='float64')
    c = m.geom.get_coord().skycoord.icrs
    sep = skydir.separation(c).deg
    phi = skydir.position_angle(c).rad - np.radians(pos_angle)
    m.data = 100. - (sep * np.cos(phi) / 0.06)**2 - \
        (sep * np.sin(phi) / 0.03)**2

    o = fit_error_ellipse(m, dpix=2)
    assert_allclose(o['pos_err_semimajor'], 0.06, rtol=1E-2)
    assert_allclose(o['pos_err_semiminor'], 0.03, rtol=1E-2)
    assert_allclose(o['pos_angle'], pos_angle, atol=0.5)
