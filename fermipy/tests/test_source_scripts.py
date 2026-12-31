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
