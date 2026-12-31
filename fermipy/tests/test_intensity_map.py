# Licensed under a 3-clause BSD style license - see LICENSE.rst
from __future__ import absolute_import, division, print_function
import numpy as np
import pytest
from numpy.testing import assert_allclose
from fermipy.hpx_utils import HPX
from fermipy.skymap import HpxMap
from fermipy.scripts.intensity_map import intensity_cube
from fermipy.diffuse.residual_cr import ResidualCR


@pytest.mark.parametrize('order', [3, 4, 5])
def test_intensity_cube(order):

    # Exposure does not depend on the pixel size
    ebins = np.logspace(2, 4, 3)
    ccube = HpxMap(np.full((2, 12 * 16**2), 4.0),
                   HPX(16, True, 'GAL', ebins=ebins))
    bexpcube = HpxMap(np.full((3, 12 * 16**2), 2.0),
                      HPX(16, True, 'GAL', ebins=np.logspace(2, 5, 4)))
    o = intensity_cube(ccube, bexpcube, order)
    assert_allclose(o.data, 4.0 * 4.0**(4 - order) / 2.0)


@pytest.mark.parametrize('order', [3, 5])
def test_residual_cr_match_cubes_exposure(order):

    ebins = np.logspace(2, 4, 3)
    ccube = HpxMap(np.full((2, 12 * 16**2), 4.0),
                   HPX(16, True, 'GAL', ebins=ebins))
    bexpcube = HpxMap(np.full((3, 12 * 16**2), 2.0),
                      HPX(16, True, 'GAL', ebins=np.logspace(2, 5, 4)))
    matched = ResidualCR._match_cubes(ccube, ccube, bexpcube, bexpcube, order)
    assert_allclose(matched['bexpcube_clean'].data, 2.0)
    assert_allclose(matched['bexpcube_dirty'].data, 2.0)
