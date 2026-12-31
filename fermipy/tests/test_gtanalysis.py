# Licensed under a 3-clause BSD style license - see LICENSE.rst
from __future__ import absolute_import, division, print_function
import os
import numpy as np
from numpy.testing import assert_allclose
from astropy.tests.helper import pytest
from astropy.table import Table
from fermipy.tests.utils import requires_dependency,\
    requires_st_version, requires_git_version, create_diffuse_dir
from fermipy import spectrum

from fermipy import gtanalysis
#try:
#    from fermipy import gtanalysis
#except ImportError:
#    pass

# Skip tests in this file if Fermi ST aren't available
pytestmark = requires_st_version('02-00-00')


@pytest.fixture(scope='module')
def create_draco_analysis(request, tmpdir_factory):
    path = tmpdir_factory.mktemp('draco')
    url = 'https://raw.githubusercontent.com/fermiPy/fermipy-extras/master/data/fermipy_test_draco.tar.gz'
    outfile = path.join('fermipy_test_draco.tar.gz')
    dirname = path.join()
    os.system('curl -o %s -OL %s' % (outfile, url))
    os.system('cd %s;tar xzf %s' % (dirname, outfile))
    
    request.addfinalizer(lambda: path.remove(rec=1))

    cfgfile = path.join('fermipy_test_draco', 'config.yaml')
    if not os.path.isfile(str(cfgfile)):
        raise RuntimeError("Failed to install config file %s" % str(cfgfile))
    gta = gtanalysis.GTAnalysis(str(cfgfile))
    gta.setup()

    return gta


@pytest.fixture(scope='module')
def create_pg1553_analysis(request, tmpdir_factory):
    path = tmpdir_factory.mktemp('pg1553')
    url = 'https://raw.githubusercontent.com/fermiPy/fermipy-extras/master/data/fermipy_test_pg1553.tar.gz'
    outfile = path.join('fermipy_test_pg1553.tar.gz')
    dirname = path.join()
    os.system('curl -o %s -OL %s' % (outfile, url))
    os.system('cd %s;tar xzf %s' % (dirname, outfile))

    ft2_files = ['P8_P302_TRANSIENT020E_239557414_242187214_ft2.fits',
                 'P8_P302_TRANSIENT020E_247446814_250076614_ft2.fits',
                 'P8_P302_TRANSIENT020E_255336214_257966014_ft2.fits',
                 'P8_P302_TRANSIENT020E_242187214_244817014_ft2.fits',
                 'P8_P302_TRANSIENT020E_250076614_252706414_ft2.fits',
                 'P8_P302_TRANSIENT020E_257966014_260595814_ft2.fits',
                 'P8_P302_TRANSIENT020E_244817014_247446814_ft2.fits',
                 'P8_P302_TRANSIENT020E_252706414_255336214_ft2.fits',
                 'P8_P302_TRANSIENT020E_260595814_263225614_ft2.fits']

    for f in ft2_files:
        url = 'https://raw.githubusercontent.com/fermiPy/fermipy-extras/master/data/ft2/%s' % f
        outfile = path.join('fermipy_test_pg1553', f)
        os.system('curl -o %s -OL %s' % (outfile, url))

    request.addfinalizer(lambda: path.remove(rec=1))

    cfgfile = path.join('fermipy_test_pg1553', 'config.yaml')
    if not os.path.isfile(str(cfgfile)):
        raise RuntimeError("Failed to install config file %s" % str(cfgfile))

    gta = gtanalysis.GTAnalysis(str(cfgfile))
    gta.setup()

    return gta


def test_gtanalysis_setup(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.print_roi()


def test_print_model(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.print_model()


def test_print_params(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.print_params(True)


def test_gtanalysis_write_roi(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.write_roi('test', make_plots=True)


def test_gtanalysis_load_roi(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit0')

    src = gta.roi['4FGL J1725.5+5851']

    prefactor = src.spectral_pars['Prefactor']
    index = src.spectral_pars['Index']
    assert_allclose(prefactor['value'] * prefactor['scale'],
                    3.528e-13, rtol=1E-3)
    assert_allclose(index['value'] * index['scale'], -2.243, rtol=1E-3)
    assert_allclose(src['flux'], 5.041e-10, rtol=1E-3)
    assert_allclose(src['flux_err'], np.nan, rtol=1E-3)
    assert_allclose(src['eflux'], 1.172e-06, rtol=1E-3)
    assert_allclose(src['eflux_err'], np.nan, rtol=1E-3)

    gta.load_roi('fit1')
    src = gta.roi['4FGL J1725.5+5851']
    prefactor = src.spectral_pars['Prefactor']
    index = src.spectral_pars['Index']
    assert_allclose(prefactor['value'] *
                    prefactor['scale'], 3.526e-13, rtol=1E-3)
    assert_allclose(index['value'] * index['scale'], -2.044, rtol=1E-3)
    assert_allclose(src['flux'], 5.471e-10, rtol=1E-3)
    assert_allclose(src['flux_err'], 6.42e-11, rtol=1E-3)
    assert_allclose(src['eflux'], 1.375e-06, rtol=1E-3)
    assert_allclose(src['eflux_err'], 1.59766e-07, rtol=1E-3)
    assert_allclose(src['ts'], 210.20, rtol=1E-3)
    assert_allclose(src['npred'], 173.24, rtol=1E-3)


def test_gtanalysis_optimize(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit0')
    gta.optimize()
    gta.write_roi('test', make_plots=False)


def test_gtanalysis_fit(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit0')
    gta.free_sources(distance=3.0, pars='norm')
    gta.write_xml('fit_test')
    fit_output0 = gta.fit(optimizer='MINUIT')
    gta.load_xml('fit_test')
    fit_output1 = gta.fit(optimizer='NEWMINUIT')

    assert (np.abs(fit_output0['loglike'] - fit_output1['loglike']) < 0.01)


#@requires_git_version('00-00-01')
#@requires_git_version('99-00-01')
def test_gtanalysis_fit_newton(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit0')
    gta.free_sources(distance=3.0, pars='norm')
    gta.write_xml('fit_test')
    fit_output0 = gta.fit(optimizer='MINUIT')
    gta.load_xml('fit_test')
    fit_output1 = gta.fit(optimizer='NEWTON')

    assert (np.abs(fit_output0['loglike'] - fit_output1['loglike']) < 0.01)


def test_gtanalysis_profile_parameter(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    name = '4FGL J1725.5+5851'
    gta.free_sources(False)
    gta.free_source(name)
    gta.fit()

    # Compare with a direct scan of the index
    idx = gta.like.par_index(name, 'Index')
    val = gta.like[idx].getValue()
    xvals = np.linspace(1.6, 2.5, 5)
    loglike = []
    for x in xvals:
        gta.like[idx] = x
        gta.like.syncSrcParams(name)
        loglike += [-gta.like()]
    gta.like[idx] = val
    gta.like.syncSrcParams(name)

    o = gta.profile(name, 'Index', xvals=xvals)
    assert_allclose(o['loglike'], loglike, atol=1E-3)
    assert_allclose(gta.like[idx].getValue(), val)
    o = gta.profile(name, 'Index')
    assert_allclose(np.max(o['dloglike']), 0.0, atol=0.05)


def test_gtanalysis_profile_energy_range(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    name = '4FGL J1725.5+5851'
    gta.free_sources(False)
    gta.free_source(name)

    # The energy range must be restored
    loge_bounds = np.copy(gta.loge_bounds)
    gta.profile(name, 'Prefactor', logemin=3.25, logemax=3.5,
                xvals=np.array([0.5, 1.0]))
    assert_allclose(gta.loge_bounds, loge_bounds)


def test_gtanalysis_tsmap(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    gta.tsmap(model={}, make_plots=True, prefix='tsmap_default')
    gta.config['plotting']['label_source'] = None
    gta.config['plotting']['label_ts_threshold'] = 25.0
    gta.tsmap(model={}, make_plots=True, prefix='tsmap_ts25')

    gta.config['plotting']['label_source'] = ['draco',
                                              '4FGL J1741.2+5739',
                                              '4FGL J1742.5+5944']
    gta.config['plotting']['label_ts_threshold'] = 0.0
    gta.tsmap(model={}, make_plots=True, prefix='tsmap_label_source')
    gta.config['plotting']['label_source'] = None
    

def test_gtanalysis_psmap(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    gta.write_model_map(model_name="model01")
    mycmap = os.path.join(gta.workdir, 'ccube_00.fits')
    mymmap = os.path.join(gta.workdir, 'mcube_model01_00.fits')
    print('cmap and mmap %s %s' %(mycmap, mymmap))
    gta.psmap(cmap=mycmap, mmap=mymmap, make_plots=True, emin=1000, emax=10000, nbinloge=4, outfile='test_psmap', chatter=3, prefix='test_img')


#@requires_git_version('99-00-01')
def test_gtanalysis_tscube(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    gta.tscube(model={}, make_plots=True)


def test_gtanalysis_residmap(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    gta.residmap(model={}, make_plots=True)
    gta.residmap(model={'SpatialModel': 'Gaussian',
                        'Index': 2.0,
                        'SpatialWidth': 0.1 },
                 make_plots=True)


def test_gtanalysis_create_restore_residmap_consistency(create_diffuse_dir,
                                                        create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    gta.optimize()
    gta.write_roi('restore_consistency_test', make_plots=False)

    ref = gta.residmap(model={}, make_plots=False,
                       prefix='restore_consistency_ref')
    ref_mean = np.nanmean(ref['excess'].data)
    ref_model_means = np.array([np.nanmean(c.model_counts_map().data)
                                for c in gta.components])

    infile = os.path.join(gta.workdir, 'restore_consistency_test.npy')
    gta_reloaded = gtanalysis.GTAnalysis.create(infile)
    out = gta_reloaded.residmap(model={}, make_plots=False,
                                prefix='restore_consistency_cmp')
    out_mean = np.nanmean(out['excess'].data)
    out_model_means = np.array([np.nanmean(c.model_counts_map().data)
                                for c in gta_reloaded.components])

    assert_allclose(out_mean, ref_mean, rtol=1E-3, atol=1E-10)
    assert_allclose(out_model_means, ref_model_means, rtol=1E-3, atol=1E-10)


def test_gtanalysis_load_roi_same_instance_consistency(
        create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    gta.optimize()
    gta.write_roi('load_roi_same_instance_test', make_plots=False)

    ref = gta.residmap(model={}, make_plots=False,
                       prefix='load_roi_same_instance_ref')
    ref_mean = np.nanmean(ref['excess'].data)
    ref_model_means = np.array([np.nanmean(c.model_counts_map().data)
                                for c in gta.components])

    gta.load_roi('load_roi_same_instance_test')
    out = gta.residmap(model={}, make_plots=False,
                       prefix='load_roi_same_instance_cmp')
    out_mean = np.nanmean(out['excess'].data)
    out_model_means = np.array([np.nanmean(c.model_counts_map().data)
                                for c in gta.components])

    assert_allclose(out_mean, ref_mean, rtol=1E-3, atol=1E-10)
    assert_allclose(out_model_means, ref_model_means, rtol=1E-3, atol=1E-10)


def _no_edisp_counts(c, name):
    """Predicted counts of a source computed without energy dispersion:
    log-trapezoid integral of (source-map plane sum) x dN/dE in each
    energy bin of the component."""
    import pyLikelihood
    from astropy.io import fits

    energies = np.asarray(c.energies, float)
    with fits.open(c.files['srcmap']) as hdulist:
        planes = np.asarray(hdulist[name].data, float)
    planes = planes.reshape(len(energies), -1).sum(axis=1)
    fn = c.like[name].src.spectrum()
    dnde = np.array([fn(pyLikelihood.dArg(float(e))) for e in energies])
    dlne = np.log(energies[1:] / energies[:-1])
    return 0.5 * dlne * (planes[:-1] * dnde[:-1] * energies[:-1] +
                         planes[1:] * dnde[1:] * energies[1:])


def test_gtanalysis_edisp_disable(create_diffuse_dir, create_draco_analysis):
    """The sources in edisp_disable must be modeled without energy
    dispersion, both as built by setup() and after load_roi() (#683)."""
    gta = create_draco_analysis
    names = gta.config['gtlike']['edisp_disable']
    assert gta.config['gtlike']['edisp'] and names

    def check_no_edisp():
        for c in gta.components:
            for name in names:
                assert not c.like[name].src.use_edisp()
                assert_allclose(c.like._srcCnts(name),
                                _no_edisp_counts(c, name), rtol=1E-4)

    gta.write_roi('edisp_disable_test', make_plots=False)

    # Likelihood built from the XML model written by setup()
    gta._create_likelihood()
    check_no_edisp()

    gta.load_roi('edisp_disable_test')
    check_no_edisp()

    # Enabling energy dispersion for one of them must take effect...
    c = gta.components[0]
    gta.set_edisp_flag('isodiff', True)
    assert c.like['isodiff'].src.use_edisp()
    assert not np.allclose(c.like._srcCnts('isodiff'),
                           _no_edisp_counts(c, 'isodiff'), rtol=1E-3)

    # ...and so must disabling it again
    gta.set_edisp_flag('isodiff', False)
    check_no_edisp()


def test_gtanalysis_add_source_edisp(create_diffuse_dir,
                                     create_draco_analysis):
    """A source added at runtime must have the same energy dispersion
    state as after its source map is rebuilt."""
    gta = create_draco_analysis
    name = 'edisp_test_source'
    gta.add_source(name, {'ra': 260.0, 'dec': 57.9,
                          'SpectrumType': 'PowerLaw', 'Index': 2.0,
                          'Scale': 1000, 'Prefactor': 1e-11})
    try:
        for c in gta.components:
            assert c.like[name].src.use_edisp()
        cnts = [np.array(c.like._srcCnts(name)) for c in gta.components]

        gta.reload_source(name)
        for c, ref in zip(gta.components, cnts):
            assert_allclose(c.like._srcCnts(name), ref, rtol=1E-4)
            assert not np.allclose(ref, _no_edisp_counts(c, name), rtol=1E-3)
    finally:
        gta.delete_source(name)


#@requires_git_version('02-00-00')
def test_gtanalysis_extension_ebin_default_bins(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    name = '4FGL J1725.5+5851'
    gta.free_sources(False)
    gta.free_source(name)
    o = gta.extension(name, fit_ebin=True, reoptimize=False,
                      update=False, make_plots=False, write_fits=False,
                      write_npy=False)
    assert len(o['ebin_ts_ext']) == gta.enumbins
    assert_allclose(o['ebin_e_min'], gta.energies[:-1])
    assert_allclose(o['ebin_dloglike'][:, 0], 0.0, atol=0.1)


def test_gtanalysis_extension_ebin_reoptimize(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    name = '4FGL J1725.5+5851'
    gta.free_sources(False)
    gta.free_source(name)
    o = gta.extension(name, fit_ebin=True, reoptimize=True,
                      update=False, make_plots=False, write_fits=False,
                      write_npy=False)
    # A width of zero is equivalent to the point-source hypothesis
    assert_allclose(o['ebin_dloglike'][:, 0], 0.0, atol=0.1)


def test_gtanalysis_find_sources(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    np.random.seed(1)

    src0 = {'SpatialModel': 'PointSource',
            'Index': 2.0, 'offset_glon': 0.0, 'offset_glat': 2.5,
            'Prefactor': 1E-12}

    src1 = {'SpatialModel': 'PointSource',
            'Index': 2.0, 'offset_glon': 0.0, 'offset_glat': -2.5,
            'Prefactor': 1E-12}

    gta.add_source('src0', src0)
    gta.add_source('src1', src1)
    gta.simulate_roi()
    src0 = gta.delete_source('src0')
    src1 = gta.delete_source('src1')

    gta.find_sources()

    diff_sources = [s.name for s in gta.roi.sources if s.diffuse]
    newsrcs0 = gta.get_sources(skydir=src0.skydir, distance=0.3,
                               exclude=diff_sources)
    newsrcs1 = gta.get_sources(skydir=src1.skydir, distance=0.3,
                               exclude=diff_sources)

    assert(len(newsrcs0) == 1)
    assert(len(newsrcs1) == 1)

    newsrc0 = newsrcs0[0]
    newsrc1 = newsrcs1[0]

    sep0 = src0.skydir.separation(newsrc0.skydir).deg
    sep1 = src1.skydir.separation(newsrc1.skydir).deg

    assert(sep0 < 1.5*newsrc0['pos_r99'])
    assert(sep1 < 1.5*newsrc1['pos_r99'])

    flux_diff0 = (np.abs(src0['flux'] - newsrc0['flux']) /
                  newsrc0['flux_err'])
    flux_diff1 = (np.abs(src1['flux'] - newsrc1['flux']) /
                  newsrc1['flux_err'])

    assert(flux_diff0 < 3.0)
    assert(flux_diff1 < 3.0)


def test_gtanalysis_sed(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.load_roi('fit1')
    np.random.seed(1)
    gta.simulate_roi()

    params = gta.roi['draco'].params

    prefactor = 3E-12
    index = 1.9
    scale = params['Scale']['value']
    emin = gta.energies[:-1]
    emax = gta.energies[1:]

    flux_true = spectrum.PowerLaw.eval_flux(emin, emax,
                                            [prefactor, -index], scale)

    gta.simulate_source({'SpatialModel': 'PointSource',
                         'Index': index,
                         'Scale': scale,
                         'Prefactor': prefactor})

    gta.free_source('draco')
    gta.fit()

    o = gta.sed('draco', make_plots=True)

    flux_resid = (flux_true - o['flux']) / o['flux_err']
    assert_allclose(flux_resid, 0, atol=3.0)

    params = gta.roi['draco'].params
    index_resid = (-params['Index']['value'] - index) / \
        params['Index']['error']
    assert_allclose(index_resid, 0, atol=3.0)

    prefactor_resid = (params['Prefactor']['value'] -
                       prefactor) / params['Prefactor']['error']
    
    assert_allclose(prefactor_resid, 0, atol=3.0)
    gta.simulate_roi(restore=True)


def test_gtanalysis_extension_gaussian(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.simulate_roi(restore=True)
    gta.load_roi('fit1')
    np.random.seed(1)
    spatial_width = 0.5

    gta.simulate_source({'SpatialModel': 'RadialGaussian',
                         'SpatialWidth': spatial_width,
                         'Prefactor': 3E-12})

    o = gta.extension('draco',
                      width=[0.4, 0.45, 0.5, 0.55, 0.6],
                      spatial_model='RadialGaussian')

    assert_allclose(o['ext'], spatial_width, atol=0.1)

    gta.simulate_roi(restore=True)

#@requires_git_version('02-00-00')
def test_gtanalysis_localization(create_diffuse_dir, create_draco_analysis):
    gta = create_draco_analysis
    gta.simulate_roi(restore=True)
    gta.load_roi('fit1')
    np.random.seed(1)

    src_dict = {'SpatialModel': 'PointSource',
                'Prefactor': 4E-12,
                'glat': 36.0, 'glon': 86.0}

    gta.simulate_source(src_dict)

    src_dict['glat'] = 36.05
    src_dict['glon'] = 86.05

    gta.add_source('testloc', src_dict, free=True)
    gta.fit()

    result = gta.localize('testloc', nstep=4, dtheta_max=0.5, update=True,
                          make_plots=True)

    assert result['fit_success'] is True
    assert_allclose(result['glon'], 86.0, atol=0.02)
    assert_allclose(result['glat'], 36.0, atol=0.02)
    gta.delete_source('testloc')

    gta.simulate_roi(restore=True)


def test_gtanalysis_lightcurve(create_diffuse_dir, create_pg1553_analysis):
    gta = create_pg1553_analysis
    gta.load_roi('fit1')
    o = gta.lightcurve('4FGL J1555.7+1111', nbins=2,
                       free_radius=3.0)

    rtol = 0.02
    flux = np.array([2.953438e-08,
                     2.396414e-08])
    flux_err = np.array([1.931940e-09,
                         1.822694e-09])
    ts = np.array([1490.767,
                   1149.025])
    
    assert_allclose(o['flux'], flux, rtol=rtol)
    assert_allclose(o['flux_err'], flux_err, rtol=rtol)
    assert_allclose(o['ts'], ts, rtol=rtol)

    tab = Table.read(os.path.join(gta.workdir, o['file']))
    assert_allclose(tab['flux'], flux, rtol=rtol)
    assert_allclose(tab['flux_err'], flux_err, rtol=rtol)
    assert_allclose(tab['ts'], ts, rtol=rtol)
