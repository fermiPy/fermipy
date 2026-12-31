# Licensed under a 3-clause BSD style license - see LICENSE.rst
from __future__ import absolute_import, division, print_function
import numpy as np
from numpy.testing import assert_allclose
from fermipy import model_utils


def test_param_errors_positive_for_negative_scale():

    pars = model_utils.get_function_defaults('PowerLaw')
    pars['Index'].update({'value': 2.0, 'scale': -1.0, 'error': 0.1})
    o = model_utils.pars_dict_to_vectors('PowerLaw', pars)
    idx = model_utils.get_function_par_names('PowerLaw').index('Index')
    assert_allclose(o['param_values'][idx], -2.0)
    assert_allclose(o['param_errors'][idx], 0.1)


def test_rescale_parameter_error():

    pdict = {'name': 'Prefactor', 'value': 25.0, 'scale': 1E-13,
             'error': 5.0, 'min': 1E-5, 'max': 1E3}
    o = model_utils.make_parameter_dict(pdict)
    assert_allclose(o['value'] * o['scale'], 2.5E-12)
    assert_allclose(o['error'] * o['scale'], 5E-13)
