# Licensed under a 3-clause BSD style license - see LICENSE.rst
from __future__ import absolute_import, division, print_function
import os
import pickle
from collections import OrderedDict
import numpy as np
from numpy.testing import assert_equal
import pytest
from fermipy import utils


class _RunCommand(object):
    """Object that runs a shell command when unpickled."""

    def __init__(self, cmd):
        self.cmd = cmd

    def __reduce__(self):
        return (os.system, (self.cmd,))


class _SmuggleInArray(object):
    """Object that passes os.system to an allowed numpy constructor."""

    def __reduce__(self):
        return (np.ndarray.__reduce__(np.zeros(1))[0], (os.system, (0,), b'b'))


def test_load_npy_roundtrip(tmpdir):
    o = {'name': 'draco', 'ts': np.float64(25.3), 'npred': np.float32(10.5),
         'flux': np.linspace(1., 2., 5), 'idx': np.arange(3),
         'sources': {'src': {'ra': 260.05, 'names': ['a', 'b'],
                             'params': np.ones((2, 3))}}}
    npyfile = str(tmpdir.join('roi.npy'))
    np.save(npyfile, o)
    data = utils.load_npy(npyfile)
    assert_equal(data, utils.load_npy(npyfile, allow_pickle=True))
    assert_equal(data['flux'], o['flux'])
    assert_equal(data['sources']['src']['params'], np.ones((2, 3)))


@pytest.mark.parametrize('payload', ['top', 'nested', 'array'])
def test_load_npy_no_code_execution(tmpdir, payload):
    marker = tmpdir.join('marker')
    evil = _RunCommand('touch %s' % marker)
    o = {'top': evil,
         'nested': {'sources': {'src': {'ra': 1.0, 'cat': [evil]}}},
         'array': {'flux': _SmuggleInArray()}}[payload]
    npyfile = str(tmpdir.join('evil.npy'))
    np.save(npyfile, np.array(o, dtype=object), allow_pickle=True)
    with pytest.raises(pickle.UnpicklingError):
        utils.load_npy(npyfile)
    with pytest.raises(pickle.UnpicklingError):
        utils.load_data(npyfile)
    assert not marker.check()


def test_load_npy_allow_pickle(tmpdir):
    o = {'sources': OrderedDict(a=1)}
    npyfile = str(tmpdir.join('roi.npy'))
    np.save(npyfile, o)
    with pytest.raises(pickle.UnpicklingError, match='allow_pickle=True'):
        utils.load_npy(npyfile)
    assert utils.load_npy(npyfile, allow_pickle=True)['sources'] == o['sources']
