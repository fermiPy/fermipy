# Licensed under a 3-clause BSD style license - see LICENSE.rst
from __future__ import absolute_import, division, print_function
import numpy as np
import pytest
from numpy.testing import assert_allclose
from astropy.io import fits
from fermipy import merge_utils


def make_ccube(filename, counts, tstart, emin=1E5):

    hdu = fits.PrimaryHDU(np.full((2, 3, 4), counts, dtype='int32'))
    hdu.header['DATE-END'] = '2009-01-%02iT00:00:00' % (tstart + 1)
    ebounds = fits.BinTableHDU.from_columns(
        [fits.Column('CHANNEL', 'I', array=[1, 2]),
         fits.Column('E_MIN', 'E', unit='keV', array=[emin, 1E6]),
         fits.Column('E_MAX', 'E', unit='keV', array=[1E6, 1E7])],
        name='EBOUNDS')
    gti = fits.BinTableHDU.from_columns(
        [fits.Column('START', 'D', array=[float(tstart)]),
         fits.Column('STOP', 'D', array=[tstart + 1.])], name='GTI')
    gti.header['EXPOSURE'] = 1.0
    gti.header['TSTOP'] = tstart + 1.
    fits.HDUList([hdu, ebounds, gti]).writeto(filename)
    return filename


@pytest.mark.parametrize('nfile', [1, 2, 3])
def test_merge_wcs_counts_cubes(tmp_path, nfile):

    files = [make_ccube(str(tmp_path / ('ccube_%i.fits' % i)), 10**i, i)
             for i in range(nfile)]
    out = merge_utils.merge_wcs_counts_cubes(files)
    assert_allclose(out[0].data, sum(10**i for i in range(nfile)))
    assert_allclose(out['GTI'].data['START'], np.arange(nfile))
    assert out['GTI'].header['EXPOSURE'] == nfile
    assert out[0].header['DATE-END'] == '2009-01-%02iT00:00:00' % nfile


def test_merge_wcs_counts_cubes_ebounds_mismatch(tmp_path):

    files = [make_ccube(str(tmp_path / 'a.fits'), 1, 0),
             make_ccube(str(tmp_path / 'b.fits'), 1, 1, emin=2E5)]
    with pytest.raises(ValueError):
        merge_utils.merge_wcs_counts_cubes(files)
