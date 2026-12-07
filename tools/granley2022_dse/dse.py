"""Deep stimulus encoder (DSE) for the [Granley2023]_ phosphene model.

Shared by ``train.py``, ``evaluate.py`` and ``test_dse.py``: experimental
geometry, MNIST targets, the learned and naive encoders, simulated patients,
and the training objective.

Adapted from the hybrid neural autoencoder of Granley et al. (NeurIPS 2022),
with the forward model and staged encoder architecture of Granley et al.
(NeurIPS 2023). Only ``rho`` and ``lam`` vary across simulated patients.
"""
import gzip
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import pulse2percept as p2p
from pulse2percept.implants import DiskElectrode, ElectrodeGrid
from pulse2percept.implants.retina import RetinalImplant
from pulse2percept.models.retina import Granley2023Model

#: Percept grid of [Granley2023]_ (dva): 49 x 49 pixels of 0.5 dva.
GRID = {'xrange': (-12, 12), 'yrange': (-12, 12), 'step': 0.5}

#: Target brightness range, in model brightness units ([Granley2023]_).
TARGET_MAX = 2.0

#: Stimulus bounds of this reproduction, not of the original papers:
#: amplitude (xTh), frequency (Hz), phase duration (ms).
AMP_RANGE = (0.0, 4.0)
FREQ_RANGE = (5.0, 120.0)
PDUR_RANGE = (0.1, 1.0)

#: Simulated patients (rho in output pixels², lam): a 3 x 3 training grid and
#: 2 x 2 held-out combinations between its values.
TRAIN_PATIENTS = [(rho, lam) for rho in (25, 75, 150)
                  for lam in (0.75, 0.90, 0.97)]
TEST_PATIENTS = [(rho, lam) for rho in (50, 110) for lam in (0.82, 0.94)]

#: Encoder input range of (rho, lam), mapped to [-1, 1]:
PHI_RANGE = ((25.0, 150.0), (0.75, 0.97))

#: Naive encoder: the [Granley2023]_ reference pulse train.
NAIVE_FREQ = 20.0
NAIVE_PDUR = 0.45

MNIST_URL = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
MNIST_FILES = {
    'train-images': ('train-images-idx3-ubyte.gz', '440fcabf73cc546fa21475e81e'
                     'a370265605f56be210a4024d2ca8f203523609'),
    'train-labels': ('train-labels-idx1-ubyte.gz', '3552534a0a558bbed6aed32b30'
                     'c495cca23d567ec52cac8be1a0730e8010255c'),
    'test-images': ('t10k-images-idx3-ubyte.gz', '8d422c7b0a1c1c79245a5bcf07fe'
                    '86e33eeafee792b84584aec276f5a2dbc4e6'),
    'test-labels': ('t10k-labels-idx1-ubyte.gz', 'f7ae60f92e00ec6debd23a6088c3'
                    '1dbd2371eca3ffa0defaefb259924204aec6'),
}

#: The last 5,000 MNIST training digits are the validation split.
N_VAL = 5000


def build_implant():
    """Return the 15 x 15 epiretinal grid of [Granley2023]_ in a right eye.

    150 um disk electrodes, 400 um apart, centered on the fovea.
    """
    grid = ElectrodeGrid((15, 15), 400, electrode_type=DiskElectrode,
                         radius=75)
    return RetinalImplant(grid, eye='right')


def build_model(rho=75, lam=0.9, implant=None):
    """Return a built Granley2023Model on the 49 x 49 grid."""
    implant = build_implant() if implant is None else implant
    return Granley2023Model(implant, rho=rho, lam=lam, verbose=False,
                            **GRID).build()


def electrode_dva(model):
    """Return electrode positions (dva), in ``electrode_names`` order.

    Device coordinates are retinal coordinates: the implant is centered on
    the fovea, unrotated.
    """
    x, y = model.implant.electrode_array.coordinates(p2p.units.um)[:, :2].T
    return model.spatial.visual_field_map.ret_to_dva(x, y)


def to_visual_field(values, model):
    """Arrange per-electrode ``values`` ``(..., 225)`` as ``(..., 15, 15)``.

    Row 0 is the top of the visual field and column 0 its left edge, as in a
    percept.
    """
    x, y = electrode_dva(model)
    # Rows of the grid stay separated in y after retinotopic mapping:
    order = np.argsort(-y).reshape(15, 15)
    order = np.take_along_axis(order, np.argsort(x[order], axis=1), axis=1)
    return values[..., order]


def load_mnist(split):
    """Return MNIST ``(digits, labels)`` as uint8 arrays.

    ``split`` is 'train' (55,000), 'val' (the last 5,000 training digits), or
    'test' (the official 10,000 test digits).
    """
    source = 'test' if split == 'test' else 'train'
    arrays = []
    for kind, offset in (('images', 16), ('labels', 8)):
        key = f'{source}-{kind}'
        name, checksum = MNIST_FILES[key]
        # Same cache file as examples/plot_to_torch.py:
        path = os.path.join(p2p.datasets.get_data_dir(), f'mnist-{key}.gz')
        if not os.path.isfile(path):
            p2p.datasets.fetch_url(MNIST_URL + name, path,
                                   remote_checksum=checksum)
        with gzip.open(path) as f:
            arrays.append(np.frombuffer(f.read(), np.uint8,
                                        offset=offset).copy())
    digits = arrays[0].reshape(-1, 28, 28)
    labels = arrays[1]
    if split == 'train':
        return digits[:-N_VAL], labels[:-N_VAL]
    if split == 'val':
        return digits[-N_VAL:], labels[-N_VAL:]
    return digits, labels


def mnist_targets(digits, shape=(49, 49), pad=2):
    """Return target percepts ``(B, 1, H, W)`` with peak ``TARGET_MAX``.

    As in the original experiment: each digit is resized to the grid minus a
    ``pad``-pixel black border (square, so the aspect ratio is kept), then
    padded. Row 0 is the top of the visual field.
    """
    x = torch.as_tensor(digits, dtype=torch.float32)[:, None] / 255
    x = F.interpolate(x, size=(shape[0] - 2 * pad, shape[1] - 2 * pad),
                      mode='bilinear', align_corners=False, antialias=True)
    return F.pad(x, (pad,) * 4) * TARGET_MAX


class Patients(nn.Module):
    """Forward models of several simulated patients.

    Each patient is a ``to_torch`` snapshot of a Granley2023Model with its own
    ``rho`` and ``lam``. ``forward`` routes every batch element to the
    patient named by ``index``.
    """

    def __init__(self, phis, implant=None):
        super().__init__()
        implant = build_implant() if implant is None else implant
        self.phis = [tuple(map(float, phi)) for phi in phis]
        self.models = [build_model(rho, lam, implant)
                       for rho, lam in self.phis]
        self.forwards = nn.ModuleList(
            p2p.to_torch(m, input_kind='electrodes') for m in self.models)
        self.electrode_names = self.forwards[0].electrode_names

    def phi(self, index):
        """Return ``(rho, lam)`` ``(B, 2)`` of patients ``index`` ``(B,)``."""
        phis = torch.tensor(self.phis, device=index.device)
        return phis[index]

    def forward(self, amp, freq, pdur, index):
        """Return percepts ``(B, 1, 49, 49)``; see ``to_torch``."""
        out = amp.new_empty((amp.shape[0], 1) + self.forwards[0].shape)
        for i in index.unique().tolist():
            sel = index == i
            out[sel] = self.forwards[i](amp[sel], freq[sel], pdur[sel])
        return out


def surrogate_percept(patients, amp, freq, pdur, index, eps=0.01):
    """Return percepts with a surrogate gradient below the amplitude cutoff.

    Values equal ``patients(amp, freq, pdur, index)``. Electrodes at or below
    the cutoff have no gradient in the model; here they receive the gradient
    of their phosphene at ``amp_cutoff + eps`` (xTh), in the context of the
    actual percept: whether switching them on would lower the loss.
    Training only.
    """
    percept = patients(amp, freq, pdur, index)
    cutoff = patients.models[0].spatial.amp_cutoff
    off = amp <= cutoff
    # Value cutoff + eps, gradient 1 with respect to amp:
    probe = torch.where(off, amp + (cutoff + eps - amp).detach(), 0.0)
    ghost = patients(probe, freq.detach(), pdur.detach(), index)
    return percept + (ghost - ghost.detach())


class _Block(nn.Module):
    """Residual block of [Granley2023]_ Fig. B.1: 3 FC layers, then BN."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, width), nn.LeakyReLU(),
            nn.Linear(width, width), nn.LeakyReLU(),
            nn.Linear(width, width), nn.BatchNorm1d(width))

    def forward(self, x):
        return F.leaky_relu(x + self.layers(x))


def _bounded(z, lo, hi):
    """Map logits ``z`` smoothly into ``(lo, hi)``."""
    return lo + (hi - lo) * torch.sigmoid(z)


def _logit(value, lo, hi):
    """Inverse of ``_bounded``."""
    p = (value - lo) / (hi - lo)
    return float(np.log(p / (1 - p)))


class StimulusEncoder(nn.Module):
    """Learned stimulus encoder: target percept and ``(rho, lam)`` to pulses.

    Staged as in [Granley2023]_ Fig. B.1, at 1/4 of its width: target and
    patient parameters are encoded separately, joined, and decoded into
    amplitudes; frequency and phase duration are then predicted from the joint
    representation and the amplitudes.

    Outputs are ``(B, 225)`` in ``electrode_names`` order: amplitude (xTh) in
    ``AMP_RANGE``, frequency (Hz) in ``FREQ_RANGE`` and phase duration (ms) in
    ``PDUR_RANGE``, through a sigmoid instead of the papers' unbounded ReLU.
    Amplitudes at or below the model's ``amp_cutoff`` produce no phosphene.
    """

    def __init__(self, n_pixels=49 * 49, n_electrodes=225, width=256,
                 phi_width=64, amp0=0.5, freq0=6.0, pdur0=0.45):
        super().__init__()
        self.image = nn.Sequential(
            nn.Flatten(), nn.Linear(n_pixels, width), nn.LeakyReLU(),
            _Block(width))
        self.patient = nn.Sequential(
            nn.Linear(2, phi_width), nn.LeakyReLU(), _Block(phi_width))
        self.joint = nn.Sequential(
            nn.Linear(width + phi_width, width), nn.LeakyReLU(),
            _Block(width))
        self.amp = nn.Linear(width, n_electrodes)
        self.pulse = nn.Sequential(
            nn.Linear(width + n_electrodes, width), nn.LeakyReLU(),
            _Block(width))
        self.freq = nn.Linear(width, n_electrodes)
        self.pdur = nn.Linear(width, n_electrodes)
        # Start every electrode as a dim, small phosphene just above the
        # amplitude cutoff, where it has a gradient. Starting brighter drives
        # most electrodes below the cutoff within the first epoch.
        for head, value, bounds in ((self.amp, amp0, AMP_RANGE),
                                    (self.freq, freq0, FREQ_RANGE),
                                    (self.pdur, pdur0, PDUR_RANGE)):
            nn.init.constant_(head.bias, _logit(value, *bounds))
            with torch.no_grad():
                head.weight.mul_(0.1)
        phi_lo, phi_hi = torch.tensor(PHI_RANGE, dtype=torch.float32).T
        self.register_buffer('phi_lo', phi_lo)
        self.register_buffer('phi_hi', phi_hi)

    def forward(self, target, phi):
        """Return amplitude, frequency and phase duration, each ``(B, E)``.

        ``target`` is ``(B, 1, 49, 49)`` with peak brightness ``TARGET_MAX``;
        ``phi`` is ``(rho, lam)`` ``(B, 2)``.
        """
        phi = 2 * (phi - self.phi_lo) / (self.phi_hi - self.phi_lo) - 1
        x = self.joint(torch.cat([self.image(target / TARGET_MAX),
                                  self.patient(phi)], dim=1))
        amp = _bounded(self.amp(x), *AMP_RANGE)
        y = self.pulse(torch.cat([x, amp / AMP_RANGE[1]], dim=1))
        return (amp, _bounded(self.freq(y), *FREQ_RANGE),
                _bounded(self.pdur(y), *PDUR_RANGE))


class NaiveEncoder(nn.Module):
    """Conventional encoding: amplitude follows target brightness.

    Each electrode samples the target at its own visual-field location,
    averaged over 3 x 3 pixels (about one electrode spacing). Brightness
    ``[0, TARGET_MAX]`` maps linearly to amplitude ``[0, amp_max]`` (xTh);
    frequency (Hz) and phase duration (ms) are fixed.
    """

    def __init__(self, model, amp_max=AMP_RANGE[1], freq=NAIVE_FREQ,
                 pdur=NAIVE_PDUR):
        super().__init__()
        if not AMP_RANGE[0] < amp_max <= AMP_RANGE[1]:
            raise ValueError(f"'amp_max' must lie in {AMP_RANGE} xTh.")
        self.amp_max = float(amp_max)
        x, y = electrode_dva(model)
        grid = model.spatial.grid
        x_lim, y_lim = grid.x[0, [0, -1]], grid.y[[0, -1], 0]
        # grid_sample coordinates: -1 at the first column / row (top):
        u = 2 * (x - x_lim[0]) / (x_lim[1] - x_lim[0]) - 1
        v = 2 * (y - y_lim[0]) / (y_lim[1] - y_lim[0]) - 1
        self.register_buffer('where', torch.tensor(
            np.stack([u, v], axis=-1)[None, None], dtype=torch.float32))
        self.freq, self.pdur = float(freq), float(pdur)

    def forward(self, target):
        """Return amplitude, frequency and phase duration, each ``(B, E)``."""
        local = F.avg_pool2d(target, 3, stride=1, padding=1,
                             count_include_pad=False)
        where = self.where.expand(len(target), -1, -1, -1)
        gray = F.grid_sample(local, where, align_corners=True)[:, 0, 0]
        amp = (gray / TARGET_MAX * self.amp_max).clamp(0, self.amp_max)
        return (amp, torch.full_like(amp, self.freq),
                torch.full_like(amp, self.pdur))


#: VGG19 convolutional layers up to conv5_1, as in torchvision.
_VGG19 = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M',
          512, 512, 512, 512, 'M', 512]
_VGG19_URL = 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth'


class VGGFeatures(nn.Module):
    """ImageNet VGG19 activations at conv5_1, after its ReLU.

    Layer as in Granley et al. (2022), App. B. Takes brightness images
    ``(B, 1, H, W)``; ``TARGET_MAX`` maps to white. Weights (548 MB) are
    torchvision's, fetched once to the Torch hub cache.
    """

    def __init__(self):
        super().__init__()
        layers, n_in = [], 3
        for v in _VGG19:
            if v == 'M':
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers += [nn.Conv2d(n_in, v, 3, padding=1), nn.ReLU()]
                n_in = v
        self.features = nn.Sequential(*layers)
        state = torch.hub.load_state_dict_from_url(_VGG19_URL,
                                                   check_hash=True)
        self.features.load_state_dict({
            k[len('features.'):]: v for k, v in state.items()
            if k.startswith('features.') and
            int(k.split('.')[1]) < len(layers)})
        self.requires_grad_(False)
        self.eval()
        self.register_buffer('mean', torch.tensor(
            [0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(
            [0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x / TARGET_MAX).expand(-1, 3, -1, -1)
        return self.features((x - self.mean) / self.std)


def perceptual_loss(target, percept, vgg=None, beta=2.5e-5):
    """Return the [Granley2023]_ Eq. 8 loss per image, and its two terms.

    ``(||t - t'||² + beta ||v(t) - v(t')||²) / |t|``, with ``|t|`` the number
    of pixels. Without ``vgg``, only the pixelwise MSE.
    """
    mse = (target - percept).square().flatten(1).mean(1)
    if vgg is None:
        return mse, mse, torch.zeros_like(mse)
    n_pixels = target[0].numel()
    feat = (vgg(target) - vgg(percept)).square().flatten(1).sum(1) / n_pixels
    return mse + beta * feat, mse, beta * feat
