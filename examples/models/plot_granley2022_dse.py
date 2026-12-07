# -*- coding: utf-8 -*-
"""
===============================================================================
Granley et al. (2022/2023): Learning optimized retinal stimulation
===============================================================================

Retinal implants conventionally drive each electrode with the brightness of
the image beneath it ("naive" encoding). Epiretinal phosphenes, however, are
elongated along nerve fiber bundles and grow with current, so the predicted
percept of a naively encoded image is a blurred, streaked version of the
target.

Granley et al. (NeurIPS 2022) instead learned the encoder: a neural network
maps a target image and patient-specific parameters :math:`\\phi` to a
stimulus, and is trained through a fixed, differentiable phosphene model
:math:`f` to minimize the difference between the target :math:`t` and the
predicted percept:

.. math::

    \\min_\\theta \\mathbb{E}_{t, \\phi}\\,
    d\\left(t, f(E_\\theta(t, \\phi); \\phi)\\right).

The trained encoder approximates the inverse of :math:`f` for every
:math:`\\phi` it was trained on. [Granley2023]_ replaced the forward model with
the faster :py:class:`~pulse2percept.models.retina.Granley2023Model` and
predicted amplitude, frequency, and phase duration on every electrode.

.. important::

    This is an adapted reproduction, not a rerun of either paper. It uses the
    [Granley2023]_ forward model and encoder layout at reduced width (1.6M
    instead of 45M parameters), varies only the phosphene area ``rho`` and
    eccentricity ``lam`` (9 training patients on a grid instead of 13
    continuously sampled parameters), and bounds every pulse parameter.
    Results hold for this model and these patients only; they are not a
    prediction of what real implant users see.

The encoder was trained offline (``tools/granley2022_dse``; about 40 min on
one GPU). Electrodes below the model's amplitude cutoff have no gradient, so
training used a surrogate gradient for them: whether switching them on would
lower the loss. This example only loads the encoder and runs inference on the
CPU.
"""
# sphinx_gallery_thumbnail_number = 2

import gzip
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import pulse2percept as p2p

###############################################################################
# Implant and phosphene model
# ---------------------------
#
# As in [Granley2023]_: a 15 x 15 grid of 150 um disk electrodes, 400 um
# apart, centered on the fovea of a right eye. Percepts are 49 x 49 pixels of
# 0.5 dva. ``rho`` is the phosphene area in output pixels² at 2 xTh, and
# ``lam`` its eccentricity at 0.45 ms phase duration.
#
# Each simulated patient is one model, converted to a differentiable Torch
# module that maps per-electrode amplitude (xTh), frequency (Hz), and phase
# duration (ms) to a percept.

implant = p2p.implants.retina.RetinalImplant(
    p2p.implants.ElectrodeGrid((15, 15), 400,
                               electrode_type=p2p.implants.DiskElectrode,
                               radius=75), eye='right')
patients = [(25, 0.75), (150, 0.97), (50, 0.82), (110, 0.94)]
models = [p2p.models.retina.Granley2023Model(
    implant, rho=rho, lam=lam, xrange=(-12, 12), yrange=(-12, 12), step=0.5,
    verbose=False).build() for rho, lam in patients]
forwards = [p2p.to_torch(m, input_kind='electrodes') for m in models]
# The last two patients were not seen during training:
labels = [f'rho={rho}, lam={lam}' + ('\n(held out)' if k > 1 else '')
          for k, (rho, lam) in enumerate(patients)]

###############################################################################
# Target images
# -------------
#
# MNIST test digits (1.6 MB, downloaded once), resized to 45 x 45 pixels,
# padded to the 49 x 49 percept grid, and scaled to a peak brightness of 2,
# as in [Granley2023]_. Row 0 is the top of the visual field, as in a percept.

url = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
path = os.path.join(p2p.datasets.get_data_dir(), 'mnist-test-images.gz')
if not os.path.isfile(path):
    p2p.datasets.fetch_url(url + 't10k-images-idx3-ubyte.gz', path,
                           remote_checksum=('8d422c7b0a1c1c79245a5bcf07fe86e3'
                                            '3eafee792b84584aec276f5a2dbc4e6'))
with gzip.open(path) as f:
    digits = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
targets = torch.tensor(digits[:200] / 255, dtype=torch.float32)[:, None]
targets = 2 * F.pad(F.interpolate(targets, size=(45, 45), mode='bilinear',
                                  antialias=True), (2, 2, 2, 2))

###############################################################################
# Naive encoding
# --------------
#
# Each electrode samples the target at its own location in the visual field:
# electrode positions are mapped from the retina through the model's
# retinotopy. (Resizing the image to 15 x 15 would ignore that map, which is
# nonlinear and flips the vertical axis.) Brightness 0-2 maps linearly to
# 0-4 xTh, at a fixed 20 Hz and 0.45 ms.

x, y = implant.electrode_array.coordinates(p2p.units.um)[:, :2].T
x, y = models[0].spatial.visual_field_map.ret_to_dva(x, y)
# grid_sample coordinates, -1 at the left column and the top row:
where = torch.tensor(np.stack([x / 12, -y / 12], axis=-1),
                     dtype=torch.float32)[None, None]


def naive(target):
    # Average over 3 x 3 pixels, about one electrode spacing:
    local = F.avg_pool2d(target, 3, stride=1, padding=1,
                         count_include_pad=False)
    gray = F.grid_sample(local, where.expand(len(target), -1, -1, -1),
                         align_corners=True)[:, 0, 0]
    amp = (2 * gray).clamp(0, 4)
    return amp, torch.full_like(amp, 20.0), torch.full_like(amp, 0.45)


###############################################################################
# Learned stimulus encoder
# ------------------------
#
# The architecture follows Fig. B.1 of [Granley2023]_: the flattened target
# and the normalized ``(rho, lam)`` pass through separate residual blocks,
# are joined, and predict amplitudes. Frequency and phase duration are then
# predicted from the joint representation and the amplitudes. Sigmoids keep
# every output within the bounds of this reproduction: 0-4 xTh, 5-120 Hz,
# 0.1-1 ms. Amplitudes at or below 0.25 xTh produce no phosphene.

BOUNDS = ((0.0, 4.0), (5.0, 120.0), (0.1, 1.0))


class Block(nn.Module):
    """Three fully connected layers, batch norm, and a skip connection."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, width), nn.LeakyReLU(),
            nn.Linear(width, width), nn.LeakyReLU(),
            nn.Linear(width, width), nn.BatchNorm1d(width))

    def forward(self, x):
        return F.leaky_relu(x + self.layers(x))


class StimulusEncoder(nn.Module):

    def __init__(self, width=256, phi_width=64, n_electrodes=225):
        super().__init__()
        self.image = nn.Sequential(nn.Flatten(), nn.Linear(49 * 49, width),
                                   nn.LeakyReLU(), Block(width))
        self.patient = nn.Sequential(nn.Linear(2, phi_width), nn.LeakyReLU(),
                                     Block(phi_width))
        self.joint = nn.Sequential(nn.Linear(width + phi_width, width),
                                   nn.LeakyReLU(), Block(width))
        self.amp = nn.Linear(width, n_electrodes)
        self.pulse = nn.Sequential(nn.Linear(width + n_electrodes, width),
                                   nn.LeakyReLU(), Block(width))
        self.freq = nn.Linear(width, n_electrodes)
        self.pdur = nn.Linear(width, n_electrodes)
        # (rho, lam) of the training patients, mapped to [-1, 1]:
        self.register_buffer('phi_lo', torch.tensor([25.0, 0.75]))
        self.register_buffer('phi_hi', torch.tensor([150.0, 0.97]))

    def forward(self, target, phi):
        phi = 2 * (phi - self.phi_lo) / (self.phi_hi - self.phi_lo) - 1
        x = self.joint(torch.cat([self.image(target / 2),
                                  self.patient(phi)], dim=1))
        z_amp = self.amp(x)
        amp = BOUNDS[0][1] * torch.sigmoid(z_amp)
        y = self.pulse(torch.cat([x, amp / BOUNDS[0][1]], dim=1))
        return tuple(lo + (hi - lo) * torch.sigmoid(z) for z, (lo, hi) in
                     zip((z_amp, self.freq(y), self.pdur(y)), BOUNDS))


# Not yet distributed; see tools/granley2022_dse:
checkpoint = torch.load(
    os.path.join(p2p.datasets.get_data_dir(), 'granley2022_dse.pt'),
    map_location='cpu', weights_only=True)
encoder = StimulusEncoder(width=checkpoint['config']['width'])
encoder.load_state_dict(checkpoint['state_dict'])
encoder.eval()


def learned(target, k):
    phi = torch.tensor([patients[k]], dtype=torch.float32)
    return encoder(target, phi.expand(len(target), -1))


###############################################################################
# Predicted percepts
# ------------------
#
# Both encodings pass through the same forward model of the same patient.
# All images share one gray scale (0-2, the target range). Naive percepts
# exceed it where large phosphenes overlap and are clipped for display; the
# number in each panel is the unclipped MSE.

shown = targets[[1, 15]]
fig, axes = plt.subplots(6, 4, figsize=(7, 10.5))
with torch.no_grad():
    for col, forward in enumerate(forwards):
        axes[0, col].set_title(labels[col], fontsize=9)
        percepts = [forward(*naive(shown)), forward(*learned(shown, col))]
        for k, t in enumerate(shown):
            axes[3 * k, col].imshow(t[0], cmap='gray', vmin=0, vmax=2)
            for row, percept in enumerate(percepts, start=3 * k + 1):
                axes[row, col].imshow(percept[k, 0], cmap='gray', vmin=0,
                                      vmax=2)
                mse = float((percept[k] - t).square().mean())
                axes[row, col].text(1, 46, f'{mse:.3f}', color='yellow',
                                    fontsize=8)
for row, name in enumerate(('Target', 'Naive', 'Learned') * 2):
    axes[row, 0].set_ylabel(name)
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()

###############################################################################
# Naive percepts are too bright and too large wherever ``rho`` is large, and
# smeared along the nerve fiber bundles wherever ``lam`` is large. The learned
# encoder adapts to each patient, including the two it was not trained on.
#
# Optimized stimulation patterns
# ------------------------------
#
# The learned stimulus for the first digit, for the held-out patient with
# ``rho=110``, ``lam=0.94``. Electrodes are shown at their place in the visual
# field: rows of the grid are flipped by the retinotopic map, so electrode A1
# is at the top left. Frequency and phase duration are only shown where the
# amplitude exceeds the 0.25 xTh cutoff; light gray electrodes are inactive.

order = np.argsort(-y).reshape(15, 15)
order = np.take_along_axis(order, np.argsort(x[order], axis=1), axis=1)
with torch.no_grad():
    stim = [v[0].numpy() for v in learned(shown[:1], 3)]
active = stim[0][order] > 0.25
fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
maps = [('Naive amplitude (xTh)', naive(shown[:1])[0][0].numpy(), 'magma'),
        ('Learned amplitude (xTh)', stim[0], 'magma'),
        ('Frequency (Hz)', stim[1], 'viridis'),
        ('Phase duration (ms)', stim[2], 'cividis')]
for ax, (title, values, cmap), (lo, hi) in zip(axes, maps,
                                               (BOUNDS[0],) + BOUNDS):
    grid = values[order]
    mask = grid <= 0.25 if 'mplitude' in title else ~active
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad('0.85')
    im = ax.imshow(np.ma.masked_where(mask, grid), cmap=cm, vmin=lo, vmax=hi)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()

###############################################################################
# The naive encoder drives every electrode under the digit at 20 Hz. The
# learned encoder uses fewer electrodes and sets frequency and phase duration
# per electrode. In this model, frequency raises brightness without enlarging
# the phosphene, and longer phases make it rounder; the encoder exploits both.
# Neither relationship has been validated across the full ranges allowed here,
# and amplitude is in multiples of a threshold that is assumed not to change
# with phase duration.
#
# For large ``rho``, small phosphenes require amplitudes just above the
# 0.25 xTh cutoff. About a third of the active electrodes then sit within
# 0.1 xTh of it, so the encoding relies on accurately known thresholds.
#
# Held-out digits
# ---------------
#
# Mean squared error over 200 test digits for each patient (the paper's
# perceptual loss adds a VGG feature term, which contributes under 1% here).

mse = np.zeros((2, len(patients)))
with torch.no_grad():
    for k, forward in enumerate(forwards):
        for i, encode in enumerate((naive, lambda t: learned(t, k))):
            mse[i, k] = float((forward(*encode(targets)) - targets)
                              .square().mean())
fig, ax = plt.subplots(figsize=(6, 3))
for i, name in enumerate(('Naive', 'Learned')):
    ax.bar(np.arange(len(patients)) + 0.4 * i - 0.2, mse[i], width=0.4,
           label=name)
ax.set_xticks(np.arange(len(patients)), labels, fontsize=8)
ax.set_yscale('log')
ax.set_ylabel('MSE')
ax.legend()
fig.tight_layout()

###############################################################################
# The encoder depends on the assumed patient
# ------------------------------------------
#
# The encoder is only as good as its knowledge of :math:`\phi`. Here, stimuli
# for the patient with ``rho=150``, ``lam=0.97`` are computed assuming each of
# the four patients. Using the wrong ``rho`` in particular produces percepts
# that are too dim or too bright. [Granley2023]_ therefore estimated
# :math:`\phi` for each user from their feedback (human-in-the-loop
# optimization), which is beyond this example.

fig, axes = plt.subplots(1, 4, figsize=(8, 2.4))
with torch.no_grad():
    for k, ax in enumerate(axes):
        percept = forwards[1](*learned(shown[:1], k))
        ax.imshow(percept[0, 0], cmap='gray', vmin=0, vmax=2)
        err = float((percept - shown[:1]).square().mean())
        ax.set_title(f'assumed {labels[k].splitlines()[0]}\nMSE {err:.3f}',
                     fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
fig.tight_layout()
