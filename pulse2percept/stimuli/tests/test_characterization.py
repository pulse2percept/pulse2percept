"""Waveform characterization for pulses, pulse trains and encoders

Checks values no other test asserts directly (the exact tick of each signal
edge, the data and time dtypes, and the container shape), so that a change
in how a stimulus is stored cannot change what it delivers.
"""
import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import trapezoid

from pulse2percept.implants.retina import (ArgusII, Lorach2015Array,
                                           PRIMAPivotal)
from pulse2percept.stimuli import (AmplitudeEncoder,
                                   AsymmetricBiphasicPulse,
                                   AsymmetricBiphasicPulseTrain,
                                   BiphasicPulse, BiphasicPulseTrain,
                                   BiphasicTripletTrain, FrequencyEncoder,
                                   ImageStimulus, MonophasicPulse,
                                   PhotovoltaicEncoder, PRIMAEncoder,
                                   PulseTrain, Stimulus, VideoStimulus)


def _fake_pulse():
    """Return a three-point pulse, the minimum `PulseTrain` will tile"""
    return Stimulus([[0, -1, 0]], time=[0, 0.1, 0.2])


def _digest(stim):
    """Return a compact fingerprint of a waveform

    Records where the signal changes instead of every sample, so a long train is
    described by a few numbers. The two integrals catch a changed amplitude, and
    ``net_area`` is the charge-balance result.
    """
    # Integrate in float64: for float32 data, the precision of `trapezoid`
    # depends on the SciPy version.
    data, time = stim.data.astype(np.float64), stim.time
    edges = time[1:][np.any(np.diff(data, axis=1) != 0, axis=0)]
    return {'shape': data.shape,
            't_end': float(time[-1]),
            'n_edges': int(edges.size),
            'first_edges': [round(float(e), 6) for e in edges[:5]],
            'last_edges': [round(float(e), 6) for e in edges[-2:]],
            'abs_area': float(trapezoid(np.abs(data), time).sum()),
            'net_area': float(trapezoid(data, time).sum()),
            'peak': (round(float(data.min()), 6),
                     round(float(data.max()), 6))}


def _check_digest(actual, expected):
    """Compare two digests: areas to within rounding error, the rest exactly"""
    actual, expected = dict(actual), dict(expected)
    # Net area is a small difference of large terms, so its rounding error
    # scales with the absolute area (observed: < 1e-12 of it):
    atol = 1e-9 * expected['abs_area']
    for key in ('abs_area', 'net_area'):
        npt.assert_allclose(actual.pop(key), expected.pop(key), rtol=0,
                            atol=atol, err_msg=key)
    npt.assert_equal(actual, expected)


# One entry per (build, expected digest). Covers a zero frequency, a
# nonzero interphase gap, a delay, an explicit pulse count, a 20 s train,
# and a multi-electrode collection:
WAVEFORMS = [
    (lambda: MonophasicPulse(-20, 1, delay_dur=2, stim_dur=10),
     {'shape': (1, 6), 't_end': 10.0, 'n_edges': 2,
      'first_edges': [2.001, 3.0], 'last_edges': [2.001, 3.0],
      'abs_area': 19.98, 'net_area': -19.98, 'peak': (-20.0, 0.0)}),
    (lambda: MonophasicPulse(13, 0.45),
     {'shape': (1, 4), 't_end': 0.45, 'n_edges': 2,
      'first_edges': [0.001, 0.45], 'last_edges': [0.001, 0.45],
      'abs_area': 5.837, 'net_area': 5.837, 'peak': (0.0, 13.0)}),
    (lambda: BiphasicPulse(-20, 1, delay_dur=2, stim_dur=10),
     {'shape': (1, 9), 't_end': 10.0, 'n_edges': 4,
      'first_edges': [2.001, 3.0, 3.001, 4.0], 'last_edges': [3.001, 4.0],
      'abs_area': 39.96, 'net_area': 0.0, 'peak': (-20.0, 20.0)}),
    (lambda: BiphasicPulse(20, 0.45, interphase_dur=0.5,
                           cathodic_first=False),
     {'shape': (1, 8), 't_end': 1.4, 'n_edges': 4,
      'first_edges': [0.001, 0.45, 0.951, 1.4], 'last_edges': [0.951, 1.4],
      'abs_area': 17.96, 'net_area': 0.0, 'peak': (-20.0, 20.0)}),
    (lambda: AsymmetricBiphasicPulse(-40, 10, 1, 4, interphase_dur=1,
                                     delay_dur=2, stim_dur=15),
     {'shape': (1, 10), 't_end': 15.0, 'n_edges': 4,
      'first_edges': [2.001, 3.0, 4.001, 8.0], 'last_edges': [4.001, 8.0],
      'abs_area': 79.95, 'net_area': 0.03, 'peak': (-40.0, 10.0)}),
    (lambda: AsymmetricBiphasicPulse(40, 10, 0.45, 0.9,
                                     cathodic_first=False),
     {'shape': (1, 7), 't_end': 1.35, 'n_edges': 4,
      'first_edges': [0.001, 0.45, 0.451, 1.35], 'last_edges': [0.451, 1.35],
      'abs_area': 26.95, 'net_area': 8.97, 'peak': (-10.0, 40.0)}),
    (lambda: PulseTrain(10, _fake_pulse(), n_pulses=3, electrode='A4'),
     {'shape': (1, 10), 't_end': 1000.0, 'n_edges': 6,
      'first_edges': [0.1, 0.2, 100.1, 100.2, 200.1],
      'last_edges': [200.1, 200.2], 'abs_area': 0.3,
      'net_area': -0.3, 'peak': (-1.0, 0.0)}),
    (lambda: PulseTrain(3, _fake_pulse(), stim_dur=11),
     {'shape': (1, 4), 't_end': 11.0, 'n_edges': 2,
      'first_edges': [0.1, 0.2], 'last_edges': [0.1, 0.2], 'abs_area': 0.1,
      'net_area': -0.1, 'peak': (-1.0, 0.0)}),
    (lambda: BiphasicPulseTrain(20, 50, 0.45, stim_dur=1000),
     {'shape': (1, 141), 't_end': 1000.0, 'n_edges': 80,
      'first_edges': [0.001, 0.45, 0.451, 0.9, 50.001],
      'last_edges': [950.451, 950.9], 'abs_area': 898.0,
      'net_area': 0.0, 'peak': (-50.0, 50.0)}),
    (lambda: BiphasicPulseTrain(0, 50, 0.45, stim_dur=100),
     {'shape': (1, 2), 't_end': 100.0, 'n_edges': 0, 'first_edges': [],
      'last_edges': [], 'abs_area': 0.0, 'net_area': 0.0,
      'peak': (0.0, 0.0)}),
    (lambda: BiphasicPulseTrain(23.456, -3, 2, interphase_dur=np.pi,
                                delay_dur=np.e, stim_dur=657.456,
                                cathodic_first=False),
     {'shape': (1, 145), 't_end': 657.456, 'n_edges': 64,
      'first_edges': [2.719282, 4.718282, 7.860874, 9.859874, 45.352297],
      'last_edges': [647.3561, 649.3551], 'abs_area': 191.904,
      'net_area': 0.0, 'peak': (-3.0, 3.0)}),
    (lambda: BiphasicPulseTrain(500, 30, 0.05, n_pulses=4, stim_dur=19),
     {'shape': (1, 29), 't_end': 19.0, 'n_edges': 16,
      'first_edges': [0.001, 0.05, 0.051, 0.1, 2.001],
      'last_edges': [6.051, 6.1], 'abs_area': 11.76,
      'net_area': 0.0, 'peak': (-30.0, 30.0)}),
    (lambda: BiphasicPulseTrain(50, 50, 0.46, stim_dur=20000),
     {'shape': (1, 7001), 't_end': 20000.0, 'n_edges': 4000,
      'first_edges': [0.001, 0.46, 0.461, 0.92, 20.001],
      'last_edges': [19980.461, 19980.92], 'abs_area': 45900.0,
      'net_area': 0.0, 'peak': (-50.0, 50.0)}),
    (lambda: AsymmetricBiphasicPulseTrain(20, -1, 4, 1, 2, interphase_dur=1,
                                          delay_dur=6, stim_dur=500),
     {'shape': (1, 91), 't_end': 500.0, 'n_edges': 40,
      'first_edges': [6.001, 7.0, 8.001, 10.0, 56.001],
      'last_edges': [458.001, 460.0], 'abs_area': 89.95,
      'net_area': 69.97, 'peak': (-1.0, 4.0)}),
    (lambda: BiphasicTripletTrain(20, -3, 1, interphase_dur=1,
                                  interpulse_dur=1, delay_dur=4,
                                  stim_dur=500),
     {'shape': (1, 341), 't_end': 500.0, 'n_edges': 120,
      'first_edges': [4.001, 5.0, 6.001, 7.0, 12.001],
      'last_edges': [472.001, 473.0], 'abs_area': 179.82,
      'net_area': 0.0, 'peak': (-3.0, 3.0)}),
    (lambda: Stimulus({'A1': BiphasicPulseTrain(20, 50, 0.45, stim_dur=200),
                       'B2': BiphasicPulseTrain(30, -20, 0.45,
                                                stim_dur=200)}),
     {'shape': (2, 57), 't_end': 200.0, 'n_edges': 32,
      'first_edges': [0.001, 0.45, 0.451, 0.9, 33.334333],
      'last_edges': [167.117667, 167.566667], 'abs_area': 287.36,
      'net_area': 0.0, 'peak': (-50.0, 50.0)}),
]


@pytest.mark.parametrize('build, expected', WAVEFORMS)
def test_waveform_characterization(build, expected):
    _check_digest(_digest(build()), expected)


@pytest.mark.parametrize('build, expected', WAVEFORMS)
def test_waveform_container_invariants(build, expected):
    # Models read the data as a C-contiguous float32 matrix. Time must be
    # float64: float32 cannot resolve two points one DT apart beyond
    # t = 8.4 s, well within a 20 s train.
    stim = build()
    npt.assert_equal(stim.data.dtype, np.float32)
    npt.assert_equal(stim.time.dtype, np.float64)
    npt.assert_equal(stim.data.flags['C_CONTIGUOUS'], True)


def test_pulse_train_electrode_names():
    # A train is named after its electrode, and a collection keeps its keys as
    # names:
    npt.assert_equal(BiphasicPulseTrain(20, 50, 0.45, electrode='C3'
                                        ).electrodes, ['C3'])
    npt.assert_equal(PulseTrain(10, _fake_pulse(), n_pulses=2,
                                electrode='A4').electrodes, ['A4'])
    stim = Stimulus({'A1': BiphasicPulseTrain(20, 50, 0.45, stim_dur=200),
                     'B2': BiphasicPulseTrain(30, -20, 0.45, stim_dur=200)})
    npt.assert_equal(list(stim.electrodes), ['A1', 'B2'])


def _encoded():
    """Return the amplitude-encoder cases with fixed expected values"""
    implant = ArgusII()
    rng = np.random.RandomState(0)
    img = ImageStimulus(rng.rand(60, 60).astype(np.float32))
    vid = VideoStimulus(rng.rand(60, 60, 4).astype(np.float32),
                        time=np.arange(4) * 50.0)
    return [('amp-image', AmplitudeEncoder(implant, freq=20).encode(img)),
            ('amp-video', AmplitudeEncoder(implant, freq=20).encode(vid))]


@pytest.mark.parametrize('name, expected', [
    ('amp-image', {'shape': (60, 421), 't_end': 500.0, 'n_frames': 1,
                   'frame_dur': 500.0}),
    ('amp-video', {'shape': (60, 169), 't_end': 200.0, 'n_frames': 4,
                   'frame_dur': 50.0}),
])
def test_encoder_characterization(name, expected):
    stim = dict(_encoded())[name]
    meta = stim.metadata['encoder']
    npt.assert_equal({'shape': stim.data.shape,
                      't_end': float(stim.time[-1]),
                      'n_frames': int(meta['frame_time'].size),
                      'frame_dur': float(meta['frame_dur'])}, expected)
    npt.assert_equal(stim.data.dtype, np.float32)
    npt.assert_equal(stim.time.dtype, np.float64)


def _encoded_waveforms():
    """Return frequency and optical encodings as {name: build}"""
    rng = np.random.RandomState(0)
    img = ImageStimulus(rng.rand(60, 60).astype(np.float32))
    vid = VideoStimulus(rng.rand(60, 60, 4).astype(np.float32),
                        time=np.arange(4) * 50.0)
    return {
        'freq-video': lambda: FrequencyEncoder(
            ArgusII(raster=None), freq_range=(0, 100), clock=1).encode(vid),
        'freq-raster': lambda: FrequencyEncoder(
            ArgusII(), freq_range=(0, 60)).encode(vid),
        'pv-image': lambda: PhotovoltaicEncoder(
            Lorach2015Array(), irradiance=4, freq=40, pulse_dur=4,
            wavelength=915).encode(img),
        'prima-video': lambda: PRIMAEncoder(PRIMAPivotal()).encode(vid),
    }


@pytest.mark.parametrize('name, expected', [
    ('freq-video',
     {'shape': (60, 1233), 't_end': 200.0, 'n_edges': 704,
      'first_edges': [0.001, 0.46, 0.461, 0.92, 11.001],
      'last_edges': [199.461, 199.92], 'abs_area': 28228.5,
      'net_area': 0.0, 'peak': (-50.0, 50.0),
      'electrodes': ('A1', 'F10'), 'unit': 'uA'}),
    ('freq-raster',
     {'shape': (60, 638), 't_end': 200.0, 'n_edges': 364,
      'first_edges': [0.001, 0.46, 0.461, 0.92, 2.001],
      'last_edges': [198.461, 198.92], 'abs_area': 14229.0,
      'net_area': 0.0, 'peak': (-50.0, 50.0),
      'electrodes': ('A1', 'F10'), 'unit': 'uA'}),
    ('pv-image',
     {'shape': (142, 5501), 't_end': 500.0, 'n_edges': 2820,
      'first_edges': [0.001, 0.169, 0.273, 0.341, 0.39],
      'last_edges': [478.593, 478.682], 'abs_area': 22058.16,
      'net_area': 22058.16, 'peak': (0.0, 4.0),
      'electrodes': ('A5', 'L12'), 'unit': 'mW/mm^2'}),
    ('prima-video',
     {'shape': (378, 173), 't_end': 200.0, 'n_edges': 86,
      'first_edges': [0.001, 0.7, 1.4, 2.1, 2.8],
      'last_edges': [175.067, 175.767], 'abs_area': 37633.876,
      'net_area': 37633.876, 'peak': (0.0, 3.5),
      'electrodes': ('A5', 'S18'), 'unit': 'mW/mm^2'}),
])
def test_encoder_waveform_characterization(name, expected):
    stim = _encoded_waveforms()[name]()
    got = _digest(stim)
    got['electrodes'] = (str(stim.electrodes[0]), str(stim.electrodes[-1]))
    got['unit'] = str(stim.unit)
    _check_digest(got, expected)
