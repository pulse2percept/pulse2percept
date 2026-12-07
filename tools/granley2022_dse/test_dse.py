"""Tests of the DSE reproduction that need no training or VGG weights.

Run from the repository root: ``pytest tools/granley2022_dse``.
"""
import numpy as np
import numpy.testing as npt
import pytest
import torch

import dse
import evaluate
from pulse2percept.stimuli import BiphasicPulseTrain
from pulse2percept.units import xTh


@pytest.fixture(scope='module')
def patients():
    return dse.Patients([(25, 0.75), (110, 0.94)])


def _spot(row, col, shape=(49, 49)):
    """Return a target with one 3 x 3 spot of peak brightness."""
    t = torch.zeros((1, 1) + shape)
    t[..., row - 1:row + 2, col - 1:col + 2] = dse.TARGET_MAX
    return t


def test_geometry(patients):
    model = patients.models[0]
    implant = model.implant
    assert implant.eye == 'right'
    assert implant.n_electrodes == 225
    xy = implant.electrode_array.coordinates()[:, :2]
    npt.assert_allclose(np.unique(np.diff(np.unique(xy[:, 0]))), 400)
    assert {e.radius for e in implant.electrode_objects} == {75}
    assert model.spatial.grid.x.shape == (49, 49)
    assert list(patients.electrode_names) == list(implant.electrode_names)
    # Each patient differs only in rho and lam:
    assert [(m.spatial.rho, m.spatial.lam) for m in patients.models] == [
        (25, 0.75), (110, 0.94)]


def test_to_visual_field(patients):
    model = patients.models[0]
    x, y = dse.electrode_dva(model)
    gx, gy = dse.to_visual_field(x, model), dse.to_visual_field(y, model)
    assert np.all(np.diff(gx, axis=1) > 0)
    assert np.all(np.diff(gy, axis=0) < 0)
    # The retinotopic map flips y: row A (inferior retina) is on top.
    names = np.array(model.implant.electrode_names)
    assert dse.to_visual_field(names, model)[0, 0] == 'A1'


def test_mnist_targets():
    digits = np.zeros((2, 28, 28), dtype=np.uint8)
    digits[0, 4:8] = 255
    t = dse.mnist_targets(digits)
    assert t.shape == (2, 1, 49, 49)
    assert float(t.max()) == pytest.approx(dse.TARGET_MAX)
    assert float(t[..., :2, :].abs().sum()) == 0
    assert float(t[..., :, -2:].abs().sum()) == 0
    # Row 0 of the digit stays on top:
    rows = t[0, 0].sum(1)
    assert int(rows.argmax()) < 20


@pytest.mark.parametrize('electrode', ['A1', 'C12', 'H8', 'O3'])
def test_naive_registration(patients, electrode):
    model = patients.models[0]
    names = list(model.implant.electrode_names)
    k = names.index(electrode)
    x, y = dse.electrode_dva(model)
    col = int(round((x[k] + 12) / 0.5))
    row = int(round((12 - y[k]) / 0.5))
    amp, freq, pdur = dse.NaiveEncoder(model)(_spot(row, col))
    assert int(amp[0].argmax()) == k
    # The phosphene of that electrode alone peaks at the same pixel:
    percept = patients(amp * (amp == amp.max()), freq, pdur,
                       torch.zeros(1, dtype=torch.long))
    peak = np.unravel_index(int(percept.argmax()), (49, 49))
    assert abs(peak[0] - row) <= 1 and abs(peak[1] - col) <= 1


def test_naive_quadrant(patients):
    model = patients.models[0]
    t = torch.zeros(1, 1, 49, 49)
    t[..., :20, :20] = dse.TARGET_MAX
    amp = dse.NaiveEncoder(model)(t)[0][0].numpy()
    x, y = dse.electrode_dva(model)
    assert np.all(amp[(x < -3) & (y > 3)] > 0)
    assert np.all(amp[(x > 0) | (y < 0)] == 0)


def test_naive_ranges(patients):
    t = torch.rand(4, 1, 49, 49) * dse.TARGET_MAX
    amp, freq, pdur = dse.NaiveEncoder(patients.models[0], amp_max=2)(t)
    assert amp.min() >= 0 and amp.max() <= 2
    assert torch.all(freq == dse.NAIVE_FREQ)
    assert torch.all(pdur == dse.NAIVE_PDUR)
    with pytest.raises(ValueError):
        dse.NaiveEncoder(patients.models[0], amp_max=5)


def test_encoder_outputs():
    torch.manual_seed(0)
    encoder = dse.StimulusEncoder().eval()
    t = torch.rand(3, 1, 49, 49) * dse.TARGET_MAX
    phi = torch.tensor([[25, 0.75], [75, 0.9], [150, 0.97]])
    amp, freq, pdur = encoder(t, phi)
    for value, (lo, hi) in ((amp, dse.AMP_RANGE), (freq, dse.FREQ_RANGE),
                            (pdur, dse.PDUR_RANGE)):
        assert value.shape == (3, 225)
        assert torch.isfinite(value).all()
        assert value.min() >= lo and value.max() <= hi
    # Untrained, every electrode starts above the amplitude cutoff:
    assert amp.min() > 0.4 and amp.max() < 0.6
    # A single image works in eval mode:
    assert encoder(t[:1], phi[:1])[0].shape == (1, 225)


def test_gradients(patients):
    torch.manual_seed(1)
    encoder = dse.StimulusEncoder()
    t = torch.rand(8, 1, 49, 49) * dse.TARGET_MAX
    index = torch.tensor([0, 1] * 4)
    amp, freq, pdur = encoder(t, patients.phi(index))
    for value in (amp, freq, pdur):
        value.retain_grad()
    loss = dse.perceptual_loss(t, patients(amp, freq, pdur, index))[0]
    loss.mean().backward()
    for value in (amp, freq, pdur):
        assert torch.count_nonzero(value.grad) > 0.9 * value.numel()
    for head in (encoder.amp, encoder.freq, encoder.pdur):
        assert torch.count_nonzero(head.weight.grad) > 0


def test_surrogate_percept(patients):
    rng = torch.Generator().manual_seed(5)
    amp = (torch.rand(4, 225, generator=rng) * 0.6).requires_grad_()
    freq = torch.full((4, 225), 20.0)
    pdur = torch.full((4, 225), 0.45)
    index = torch.tensor([0, 1, 0, 1])
    t = torch.rand(4, 1, 49, 49) * dse.TARGET_MAX
    exact = patients(amp, freq, pdur, index)
    surrogate = dse.surrogate_percept(patients, amp, freq, pdur, index)
    npt.assert_array_equal(surrogate.detach(), exact.detach())
    off = amp.detach() <= 0.25
    grad_exact, = torch.autograd.grad(
        dse.perceptual_loss(t, exact)[0].sum(), amp)
    grad_surr, = torch.autograd.grad(
        dse.perceptual_loss(t, surrogate)[0].sum(), amp)
    assert torch.all(grad_exact[off] == 0)
    assert torch.count_nonzero(grad_surr[off]) == off.sum()
    npt.assert_allclose(grad_surr[~off], grad_exact[~off], rtol=1e-5)


def test_patients_routing(patients):
    rng = torch.Generator().manual_seed(2)
    amp = torch.rand(6, 225, generator=rng) * 4
    freq = 5 + 115 * torch.rand(6, 225, generator=rng)
    pdur = 0.1 + 0.9 * torch.rand(6, 225, generator=rng)
    index = torch.tensor([1, 0, 0, 1, 1, 0])
    with torch.no_grad():
        mixed = patients(amp, freq, pdur, index)
        for i, fwd in enumerate(patients.forwards):
            sel = index == i
            npt.assert_array_equal(mixed[sel], fwd(amp[sel], freq[sel],
                                                   pdur[sel]))


@pytest.mark.parametrize('i', [0, 1])
def test_matches_predict_percept(patients, i):
    rng = np.random.default_rng(3)
    names = patients.electrode_names
    amp = np.where(rng.random(225) < 0.3, rng.uniform(0.3, 4, 225), 0)
    freq = rng.uniform(5, 120, 225)
    pdur = rng.uniform(0.1, 1.0, 225)
    expected = patients.models[i].predict_percept({
        n: BiphasicPulseTrain(f, a * xTh, p)
        for n, a, f, p in zip(names, amp, freq, pdur) if a}).data[..., 0]
    with torch.no_grad():
        actual = patients(*(torch.tensor(v[None], dtype=torch.float32)
                            for v in (amp, freq, pdur)),
                          torch.tensor([i]))[0, 0].numpy()
    npt.assert_allclose(actual, expected, rtol=0,
                        atol=1e-5 * np.abs(expected).max())
    assert expected.max() > 0


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(4)
    encoder = dse.StimulusEncoder(width=64)
    # Non-trivial BatchNorm statistics:
    encoder.train()
    encoder(torch.rand(16, 1, 49, 49), torch.rand(16, 2) * 100)
    path = tmp_path / 'checkpoint.pt'
    torch.save({'state_dict': encoder.state_dict(),
                'config': {'width': 64, 'grid': dse.GRID}}, path)
    loaded = evaluate.load_encoder(path, torch.device('cpu'))
    encoder.eval()
    t = torch.rand(5, 1, 49, 49) * dse.TARGET_MAX
    phi = torch.tensor([[50, 0.82]] * 5)
    with torch.no_grad():
        expected = encoder(t, phi)
        for actual in (loaded(t, phi), loaded(t, phi)):
            for a, e in zip(actual, expected):
                npt.assert_array_equal(a, e)


def test_perceptual_loss_without_vgg():
    t = torch.rand(3, 1, 49, 49)
    p = torch.rand(3, 1, 49, 49)
    loss, mse, feat = dse.perceptual_loss(t, p)
    npt.assert_allclose(loss, ((t - p) ** 2).mean((1, 2, 3)), rtol=1e-6)
    assert torch.all(feat == 0)
