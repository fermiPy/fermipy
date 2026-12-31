# Licensed under a 3-clause BSD style license - see LICENSE.rst
from __future__ import absolute_import, division, print_function
import sys
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from fermipy.roi_model import ROIModel
from fermipy.scripts import cluster_sources, collect_sources
from fermipy.tests.utils import requires_dependency


@pytest.mark.parametrize('opts', [['--dist', '0.1'], ['--sigma', '3.0'],
                                  ['--dist', '0.1', '--full']])
def test_cluster_sources(tmp_path, monkeypatch, opts):

    tab = Table({'GLON': [10., 10.01, 50., 10.02], 'GLAT': [0., 0., 5., 0.],
                 'offset': [1., 1., 2., 1.], 'npred': [10., 50., 3., 10.],
                 'loc_err': [0.02] * 4, 'Source_Name': ['a', 'b', 'c', 'd']})
    infile, outfile = str(tmp_path / 'in.fits'), str(tmp_path / 'out.fits')
    tab.write(infile)
    monkeypatch.setattr(sys, 'argv', ['fermipy-cluster-sources', '--input',
                                      infile, '--output', outfile] + opts)
    cluster_sources.main()
    out = Table.read(outfile)
    ids = np.ma.filled(out['cluster_ids'], '')
    assert [str(t) for t in ids] == ['b', 'b', '', 'b']
    assert list(out['cluster_size']) == [2, 2, 0, 2]

    monkeypatch.setattr(sys, 'argv', sys.argv + ['--remove_duplicates',
                                                 '--clobber'])
    cluster_sources.main()
    assert [str(t) for t in Table.read(outfile)['Source_Name']] == ['b', 'c']


def test_collect_sources(tmp_path, monkeypatch):

    roi = ROIModel({'catalogs': [], 'sources': [
        {'name': 'PS A', 'ra': 1., 'dec': 2.}, {'name': 'B', 'ra': 3., 'dec': 2.}]})
    infile, outfile = str(tmp_path / 'in.fits'), str(tmp_path / 'out.fits')
    roi.create_table().write(infile)
    monkeypatch.setattr(sys, 'argv', ['fermipy-collect-sources', '--output',
                                      outfile, '--all_sources', infile, infile])
    collect_sources.main()
    assert len(Table.read(outfile)) == 4


@requires_dependency('Fermi ST')
@pytest.mark.parametrize('ncomp', [1, 2])
def test_make_weights_map(tmp_path, monkeypatch, ncomp):

    from fermipy.scripts import make_weights_map

    calls = []

    class GtApp(dict):

        def __init__(self, name):
            self.name = name

        def run(self, **kwargs):
            calls.append(self)

    hdu = fits.PrimaryHDU(np.zeros((1, 2, 2)))
    hdu.header.update({'CDELT2': 1.0, 'CTYPE1': 'GLON-AIT', 'CRVAL1': 0.0,
                       'CRVAL2': 0.0})
    ebounds = fits.BinTableHDU.from_columns(
        [fits.Column('E_MIN', 'E', array=[1E5]),
         fits.Column('E_MAX', 'E', array=[1E6])], name='EBOUNDS')
    for t in ['', '_00', '_01']:
        fits.HDUList([hdu, ebounds]).writeto(
            str(tmp_path / ('ccube%s.fits' % t)))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(make_weights_map.GtApp, 'GtApp', GtApp)
    monkeypatch.setattr(sys, 'argv', ['fermipy-make-wmap', '--ncomp',
                                      str(ncomp)])
    make_weights_map.main()
    app = calls[-1]
    assert app.name == 'gtwtsmap'
    if ncomp == 1:
        assert app['alphafile'] == 'none'
    else:
        assert app['alphafile'] in [c['outfile'] for c in calls
                                    if c.name == 'gtalphabkg']


def test_vstack_images_rm(tmp_path, monkeypatch):

    from types import SimpleNamespace
    from fermipy.scripts import vstack_images

    infile = tmp_path / 'plane.fits'
    infile.write_bytes(b'dummy')
    outfile = tmp_path / 'stacked.fits'

    fake_map = SimpleNamespace(
        counts=np.zeros((1, 1)),
        hpx=SimpleNamespace(write_fits=lambda *a, **k: None))
    monkeypatch.setattr(vstack_images.merge_utils, 'stack_energy_planes_hpx',
                        lambda files, hdu=None: fake_map)
    monkeypatch.setattr(sys, 'argv', ['fermipy-vstack', '-o', str(outfile),
                                      '--rm', str(infile)])
    vstack_images.main()
    assert not infile.exists()
