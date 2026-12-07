"""Evaluate trained encoders against naive encoding on held-out MNIST digits.

Usage, from this directory::

    python evaluate.py --runs RUN_DIR [RUN_DIR ...] --out OUT_DIR

Every MNIST test digit is encoded for every patient in ``dse.TRAIN_PATIENTS``
and ``dse.TEST_PATIENTS``. Writes ``results.json``, ``results.md`` and figures
to ``OUT_DIR``. Figures use the first run.

Baselines:

* naive: amplitude 0-4 xTh, linear in target brightness; 20 Hz, 0.45 ms.
* naive (tuned): per patient, the amplitude scale, frequency, and phase
  duration with the lowest mean loss on 500 training digits.
"""
import argparse
import itertools
import json
import os
import time

import matplotlib
import numpy as np
import torch

import dse

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

#: Tuning grid of the naive baseline: amplitude at TARGET_MAX (xTh),
#: frequency (Hz), phase duration (ms).
NAIVE_GRID = {'amp_max': (0.5, 0.75, 1, 1.5, 2, 3, 4),
              'freq': (5, 20, 60), 'pdur': (0.45, 1.0)}


def load_encoder(path, device):
    """Return the encoder stored at ``path``, in eval mode."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    encoder = dse.StimulusEncoder(width=ckpt['config']['width'])
    encoder.load_state_dict(ckpt['state_dict'])
    return encoder.to(device).eval()


@torch.no_grad()
def per_image(encode, patients, targets, i, vgg, batch_size=500):
    """Return per-image loss, MSE, MAE and VGG term on patient ``i``."""
    rows = []
    for t in targets.split(batch_size):
        index = torch.full((len(t),), i, device=t.device)
        out = patients(*encode(t, index), index)
        loss, mse, feat = dse.perceptual_loss(t, out, vgg)
        mae = (t - out).abs().flatten(1).mean(1)
        rows.append(torch.stack([loss, mse, mae, feat], 1))
    return torch.cat(rows).cpu().numpy()


@torch.no_grad()
def tune_naive(patients, targets, i, vgg):
    """Return the ``NAIVE_GRID`` setting with the lowest mean loss."""
    best = None
    for amp_max, freq, pdur in itertools.product(*NAIVE_GRID.values()):
        naive = dse.NaiveEncoder(patients.models[i], amp_max, freq,
                                 pdur).to(targets.device)
        loss = per_image(lambda t, _: naive(t), patients, targets, i,
                         vgg)[:, 0].mean()
        if best is None or loss < best[0]:
            best = (float(loss), {'amp_max': amp_max, 'freq': freq,
                                  'pdur': pdur})
    return best[1]


@torch.no_grad()
def stimuli(encoder, targets, phi, cutoff):
    """Return pulse parameters of active electrodes, and activity stats."""
    index = torch.zeros(len(targets), dtype=torch.long,
                        device=targets.device)
    amp, freq, pdur = encoder(targets, phi[index])
    active = amp > cutoff
    return {'amp': amp[active].cpu().numpy(),
            'freq': freq[active].cpu().numpy(),
            'pdur': pdur[active].cpu().numpy(),
            'n_active': active.sum(1).float().cpu().numpy(),
            'ever_active': active.any(0).cpu().numpy()}


@torch.no_grad()
def perturbation(encoder, patients, targets, i, rng, sigma=0.05,
                 batch_size=500):
    """Return mean MSE as encoded, with amplitude noise (``sigma`` xTh), and
    with electrodes just above the cutoff switched off.

    A large increase would show that the encoder relies on amplitudes just
    above the cutoff or on other sharp features of the model.
    """
    cutoff = patients.models[i].spatial.amp_cutoff
    sums = np.zeros(3)
    for t in targets.split(batch_size):
        index = torch.full((len(t),), i, device=t.device)
        amp, freq, pdur = encoder(t, patients.phi(index))
        noisy = amp + sigma * torch.randn(amp.shape, generator=rng,
                                          device=amp.device)
        near = (amp > cutoff) & (amp < cutoff + 0.1)
        for k, a in enumerate((amp, noisy.clamp(*dse.AMP_RANGE),
                               torch.where(near, 0.0, amp))):
            sums[k] += float(dse.perceptual_loss(
                t, patients(a, freq, pdur, index))[1].sum())
    return tuple(sums / len(targets))


def optimize_directly(patients, targets, i, start, steps=300, lr=0.05):
    """Return per-image MSE after optimizing pulse parameters directly.

    Adam on the same sigmoid logits the encoder outputs, from ``start``
    (amplitude, frequency, phase duration), per image, on pixelwise MSE.
    """
    bounds = (dse.AMP_RANGE, dse.FREQ_RANGE, dse.PDUR_RANGE)
    logits = [torch.logit((v - lo) / (hi - lo), eps=1e-4).detach()
              .requires_grad_() for v, (lo, hi) in zip(start, bounds)]
    optimizer = torch.optim.Adam(logits, lr=lr)
    index = torch.full((len(targets),), i, device=targets.device)
    for _ in range(steps + 1):
        stim = [lo + (hi - lo) * torch.sigmoid(z)
                for z, (lo, hi) in zip(logits, bounds)]
        mse = dse.perceptual_loss(targets, patients(*stim, index))[1]
        if _ == steps:
            break
        optimizer.zero_grad()
        mse.sum().backward()
        optimizer.step()
    return mse.detach().cpu().numpy()


def amortization_gap(encoder, patients, targets, which):
    """Compare learned stimuli with per-image direct optimization."""
    out = {}
    for i in which:
        index = torch.full((len(targets),), i, device=targets.device)
        with torch.no_grad():
            learned = encoder(targets, patients.phi(index))
            mse = dse.perceptual_loss(targets, patients(*learned, index))[1]
        on = [torch.full_like(learned[0], v) for v in (0.5, 6.0, 0.45)]
        out[str(patients.phis[i])] = {
            'learned': float(mse.mean()),
            'direct_from_learned': float(optimize_directly(
                patients, targets, i, learned).mean()),
            'direct_from_all_on': float(optimize_directly(
                patients, targets, i, on).mean())}
    return out


def timing(encoder, patients, device, repeats=20):
    """Return inference time (ms per batch) and peak GPU memory."""
    out = {}
    for dev in ([device, torch.device('cpu')] if device.type == 'cuda'
                else [device]):
        enc = encoder.to(dev)
        fwd = patients.forwards[0].to(dev)
        for batch in (1, 256):
            t = torch.rand(batch, 1, 49, 49, device=dev) * dse.TARGET_MAX
            phi = torch.tensor([[75.0, 0.9]], device=dev).expand(batch, -1)
            for name, fn in (('encoder', lambda: enc(t, phi)),
                             ('encoder+model', lambda: fwd(*enc(t, phi)))):
                with torch.no_grad():
                    fn()
                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                        torch.cuda.reset_peak_memory_stats(dev)
                    t0 = time.perf_counter()
                    for _ in range(repeats):
                        fn()
                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                ms = (time.perf_counter() - t0) / repeats * 1e3
                key = f'{dev.type}_batch{batch}_{name}'
                out[key + '_ms'] = ms
                if dev.type == 'cuda':
                    out[key + '_peak_mb'] = (
                        torch.cuda.max_memory_allocated(dev) / 1e6)
    encoder.to(device)
    patients.forwards[0].to(device)
    return out


def _summary(values):
    return {'mean': float(values.mean()),
            'sem': float(values.std(ddof=1) / np.sqrt(len(values)))}


def plot_percepts(encoder, naive, patients, targets, picks, which, path):
    """Target, naive and learned percepts on a shared [0, 2] gray scale."""
    n = len(which)
    fig, axes = plt.subplots(len(picks) * 2 + 1, n, figsize=(1.6 * n,
                             1.6 * (2 * len(picks) + 1)), squeeze=False)
    t = targets[picks]
    with torch.no_grad():
        for col, i in enumerate(which):
            index = torch.full((len(t),), i, device=t.device)
            rows = [patients(*naive[i](t), index),
                    patients(*encoder(t, patients.phi(index)), index)]
            rho, lam = patients.phis[i]
            held_out = '\n(held out)' if i >= 9 else ''
            axes[0, col].set_title(f'rho={rho:g}, lam={lam:g}{held_out}',
                                   fontsize=8)
            for k in range(len(t)):
                for r, img in enumerate(rows):
                    ax = axes[1 + 2 * k + r, col]
                    ax.imshow(img[k, 0].cpu(), cmap='gray', vmin=0,
                              vmax=dse.TARGET_MAX)
                    mse = float((img[k] - t[k]).square().mean())
                    ax.text(1, 47, f'{mse:.3f}', color='yellow', fontsize=6)
    for col in range(n):
        axes[0, col].imshow(t[0, 0].cpu(), cmap='gray', vmin=0,
                            vmax=dse.TARGET_MAX)
    axes[0, 0].set_ylabel('Target', fontsize=8)
    for k in range(len(picks)):
        axes[1 + 2 * k, 0].set_ylabel('Naive', fontsize=8)
        axes[2 + 2 * k, 0].set_ylabel('Learned', fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('Percepts (gray scale 0-2, clipped); MSE in yellow',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_stimulus(encoder, naive, patients, target, i, path):
    """Amplitude, frequency and phase-duration maps of one encoding."""
    model = patients.models[i]
    cutoff = model.spatial.amp_cutoff
    index = torch.full((1,), i, device=target.device)
    with torch.no_grad():
        learned = [v[0].cpu().numpy()
                   for v in encoder(target, patients.phi(index))]
        naive_amp = naive[i](target)[0][0].cpu().numpy()
        percepts = [patients(*naive[i](target), index)[0, 0].cpu(),
                    patients(*encoder(target, patients.phi(index)),
                             index)[0, 0].cpu()]
    active = dse.to_visual_field(learned[0] > cutoff, model)
    maps = [('Target', target[0, 0].cpu(), 'gray', (0, dse.TARGET_MAX)),
            ('Naive amplitude (xTh)', naive_amp, 'magma', dse.AMP_RANGE),
            ('Naive percept', percepts[0], 'gray', (0, dse.TARGET_MAX)),
            ('Learned percept', percepts[1], 'gray', (0, dse.TARGET_MAX)),
            ('Amplitude (xTh)', learned[0], 'magma', dse.AMP_RANGE),
            ('Frequency (Hz)', learned[1], 'viridis', dse.FREQ_RANGE),
            ('Phase duration (ms)', learned[2], 'cividis', dse.PDUR_RANGE)]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    for ax, (title, img, cmap, lim) in zip(axes.ravel(), maps):
        if np.ndim(img) == 1:
            grid = dse.to_visual_field(img, model)
            if title != 'Naive amplitude (xTh)':
                grid = np.ma.masked_where(~active, grid)
            elif cutoff is not None:
                grid = np.ma.masked_where(grid <= cutoff, grid)
            cm = plt.get_cmap(cmap).copy()
            cm.set_bad('0.85')
            im = ax.imshow(grid, cmap=cm, vmin=lim[0], vmax=lim[1])
            fig.colorbar(im, ax=ax, fraction=0.046)
        else:
            ax.imshow(img, cmap=cmap, vmin=lim[0], vmax=lim[1])
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[1, 3].axis('off')
    rho, lam = patients.phis[i]
    fig.suptitle(f'rho={rho:g}, lam={lam:g}; light gray: inactive '
                 f'(amplitude <= {cutoff} xTh)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_curves(histories, path):
    """Training and validation loss per epoch, with naive references."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, (name, h) in enumerate(histories.items()):
        epochs = [e['epoch'] for e in h['epochs']]
        color = f'C{k}'
        ax.plot(epochs, [e['train']['loss'] for e in h['epochs']], '-',
                color=color, label=f'{name}: train')
        ax.plot(epochs, [e['val_seen']['loss'] for e in h['epochs']], '--',
                color=color, label=f'{name}: val, training patients')
        ax.plot(epochs, [e['val_unseen']['loss'] for e in h['epochs']], ':',
                color=color, label=f'{name}: val, held-out patients')
    h = next(iter(histories.values()))
    ax.axhline(h['naive_val_seen']['loss'], color='k', lw=0.8)
    ax.text(1, h['naive_val_seen']['loss'] * 1.1, 'naive (val)', fontsize=8)
    ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (Eq. 8)')
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_histograms(stims, path):
    """Distributions of active-electrode pulse parameters."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    for ax, key, label, lim in zip(
            axes, ('amp', 'freq', 'pdur'),
            ('Amplitude (xTh)', 'Frequency (Hz)', 'Phase duration (ms)'),
            (dse.AMP_RANGE, dse.FREQ_RANGE, dse.PDUR_RANGE)):
        ax.hist(stims[key], bins=50, range=lim, color='0.3')
        ax.set_xlabel(label)
    axes[0].set_ylabel('Active electrodes')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--n-test', type=int, default=None)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(0)

    digits, labels = dse.load_mnist('test')
    targets = dse.mnist_targets(digits[:args.n_test]).to(device)
    tune = dse.mnist_targets(dse.load_mnist('train')[0][:500]).to(device)
    patients = dse.Patients(dse.TRAIN_PATIENTS + dse.TEST_PATIENTS).to(device)
    vgg = dse.VGGFeatures().to(device)
    n_seen = len(dse.TRAIN_PATIENTS)
    encoders = {os.path.basename(os.path.normpath(r)): load_encoder(
        os.path.join(r, 'checkpoint.pt'), device) for r in args.runs}
    histories = {}
    for r in args.runs:
        with open(os.path.join(r, 'history.json')) as f:
            histories[os.path.basename(os.path.normpath(r))] = json.load(f)

    naive = [dse.NaiveEncoder(m).to(device) for m in patients.models]
    tuned_settings = [tune_naive(patients, tune, i, vgg)
                      for i in range(len(patients.phis))]
    tuned = [dse.NaiveEncoder(m, **s).to(device)
             for m, s in zip(patients.models, tuned_settings)]

    results = {'n_test': len(targets), 'patients': [], 'runs': {}}
    scores = {}
    for i, phi in enumerate(patients.phis):
        entry = {'rho': phi[0], 'lam': phi[1], 'held_out': i >= n_seen,
                 'naive_tuned_setting': tuned_settings[i]}
        scores[i] = {
            'naive': per_image(lambda t, _: naive[i](t), patients, targets,
                               i, vgg),
            'naive_tuned': per_image(lambda t, _: tuned[i](t), patients,
                                     targets, i, vgg)}
        for name, enc in encoders.items():
            scores[i][name] = per_image(
                lambda t, index: enc(t, patients.phi(index)), patients,
                targets, i, vgg)
        for key, s in scores[i].items():
            entry[key] = {m: _summary(s[:, k]) for k, m in
                          enumerate(('loss', 'mse', 'mae', 'vgg'))}
        for name in encoders:
            # Per-image comparison, on the training objective:
            entry[name]['frac_better_than_naive'] = float(
                (scores[i][name][:, 0] < scores[i]['naive'][:, 0]).mean())
            entry[name]['frac_better_than_tuned'] = float(
                (scores[i][name][:, 0] < scores[i]['naive_tuned'][:, 0]
                 ).mean())
        results['patients'].append(entry)

    rng = torch.Generator(device=device).manual_seed(0)
    cutoff = patients.models[0].spatial.amp_cutoff
    # Electrodes whose 3 x 3 neighborhood is ever bright in a test target:
    sampler = dse.NaiveEncoder(patients.models[0], amp_max=1).to(device)
    covered = (sampler(targets)[0] > 0.1).any(0).cpu().numpy()
    for name, enc in encoders.items():
        run = {}
        for group, sel in (('seen', range(n_seen)),
                           ('held_out', range(n_seen, len(patients.phis)))):
            for key in ('naive', 'naive_tuned', name):
                s = np.concatenate([scores[i][key] for i in sel])
                run[f'{group}_{key}'] = {
                    m: _summary(s[:, k]) for k, m in
                    enumerate(('loss', 'mse', 'mae', 'vgg'))}
        stats, perturb = {}, {}
        for i, phi in enumerate(patients.phis):
            st = stimuli(enc, targets[:2000], patients.phi(torch.tensor(
                [i], device=device)), cutoff)
            stats[str(phi)] = {
                'active_per_image': float(st['n_active'].mean()),
                'never_active': int((~st['ever_active']).sum()),
                'never_active_in_target_area': int(
                    (~st['ever_active'] & covered).sum()),
                'near_cutoff': float(np.mean(st['amp'] < cutoff + 0.1)),
                'amp_median': float(np.median(st['amp'])),
                'freq_median': float(np.median(st['freq'])),
                'pdur_median': float(np.median(st['pdur'])),
                'pdur_at_max': float(np.mean(
                    st['pdur'] > dse.PDUR_RANGE[1] - 0.01)),
                'freq_at_max': float(np.mean(
                    st['freq'] > dse.FREQ_RANGE[1] - 1)),
                'amp_at_max': float(np.mean(
                    st['amp'] > dse.AMP_RANGE[1] - 0.04))}
            perturb[str(phi)] = dict(zip(
                ('mse', 'mse_amp_noise_0.05', 'mse_near_cutoff_off'),
                perturbation(enc, patients, targets[:2000], i, rng)))
        run['stimuli'] = stats
        run['perturbation'] = perturb
        results['runs'][name] = run
    results['covered_electrodes'] = int(covered.sum())

    first = next(iter(encoders))
    # Training extremes and one held-out patient:
    results['amortization_gap'] = amortization_gap(
        encoders[first], patients, targets[:200], [0, 4, 8, 12])
    results['timing'] = timing(encoders[first], patients, device)
    results['training'] = {
        name: {k: h.get(k) for k in ('train_seconds', 'peak_gpu_bytes',
                                     'checkpoint_bytes', 'n_params',
                                     'environment', 'args')}
        for name, h in histories.items()}
    with open(os.path.join(args.out, 'results.json'), 'w') as f:
        json.dump(results, f, indent=1)
    write_table(results, list(encoders), os.path.join(args.out,
                                                      'results.md'))

    # Figures, from the first run:
    enc = encoders[first]
    picks = [int(np.flatnonzero(labels[:len(targets)] == d)[0])
             for d in (2, 5)]
    which = [0, 4, 8, 6, 9, 10, 11, 12]
    for k, pick in enumerate(picks):
        plot_percepts(enc, naive, patients, targets, [pick], which,
                      os.path.join(args.out, f'percepts_{k}.png'))
    plot_stimulus(enc, naive, patients, targets[picks[0]:picks[0] + 1], 4,
                  os.path.join(args.out, 'stimulus_rho75_lam0.9.png'))
    plot_stimulus(enc, naive, patients, targets[picks[0]:picks[0] + 1], 12,
                  os.path.join(args.out, 'stimulus_rho110_lam0.94.png'))
    plot_curves(histories, os.path.join(args.out, 'curves.png'))
    plot_histograms(stimuli(enc, targets[:2000], patients.phi(torch.tensor(
        [4], device=device)), cutoff), os.path.join(args.out,
                                                    'histograms.png'))
    # Worst learned encodings relative to tuned naive, across all patients:
    diff = np.stack([scores[i][first][:, 0] - scores[i]['naive_tuned'][:, 0]
                     for i in range(len(patients.phis))])
    worst = np.dstack(np.unravel_index(np.argsort(diff, axis=None)[::-1][:6],
                                       diff.shape))[0]
    plot_worst(enc, tuned, patients, targets, worst,
               os.path.join(args.out, 'worst.png'))
    print(open(os.path.join(args.out, 'results.md')).read())


def plot_worst(encoder, tuned, patients, targets, worst, path):
    """Images where the learned encoder loses most to tuned naive."""
    fig, axes = plt.subplots(3, len(worst), figsize=(1.6 * len(worst), 5))
    with torch.no_grad():
        for col, (i, j) in enumerate(worst):
            t = targets[j:j + 1]
            index = torch.full((1,), int(i), device=t.device)
            imgs = [t, patients(*tuned[i](t), index),
                    patients(*encoder(t, patients.phi(index)), index)]
            for row, img in enumerate(imgs):
                axes[row, col].imshow(img[0, 0].cpu(), cmap='gray', vmin=0,
                                      vmax=dse.TARGET_MAX)
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
            rho, lam = patients.phis[i]
            axes[0, col].set_title(f'#{j}\nrho={rho:g}, lam={lam:g}',
                                   fontsize=7)
    for row, name in enumerate(('Target', 'Naive (tuned)', 'Learned')):
        axes[row, 0].set_ylabel(name, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_table(results, names, path):
    """Write per-patient and aggregate results as Markdown."""
    def fmt(s):
        return f"{s['mean']:.4f} ± {s['sem']:.4f}"

    lines = [f"Test digits: {results['n_test']}\n"]
    for name in names:
        lines += [f"## {name}\n",
                  '| rho | lam | | naive MSE | tuned naive MSE | learned MSE '
                  '| learned MAE | naive MAE | learned loss | learned VGG '
                  'term | better than tuned |',
                  '|---|---|---|---|---|---|---|---|---|---|---|']
        for p in results['patients']:
            lines.append(
                f"| {p['rho']:g} | {p['lam']:g} | "
                f"{'held out' if p['held_out'] else ''} | "
                f"{fmt(p['naive']['mse'])} | {fmt(p['naive_tuned']['mse'])} "
                f"| {fmt(p[name]['mse'])} | {fmt(p[name]['mae'])} | "
                f"{fmt(p['naive']['mae'])} | {fmt(p[name]['loss'])} | "
                f"{p[name]['vgg']['mean']:.5f} | "
                f"{100 * p[name]['frac_better_than_tuned']:.1f}% |")
        run = results['runs'][name]
        lines += ['', '| patients | naive loss | tuned naive loss | learned '
                  'loss | naive MSE | tuned naive MSE | learned MSE |',
                  '|---|---|---|---|---|---|---|']
        for group in ('seen', 'held_out'):
            lines.append(
                f"| {group} | {fmt(run[f'{group}_naive']['loss'])} | "
                f"{fmt(run[f'{group}_naive_tuned']['loss'])} | "
                f"{fmt(run[f'{group}_{name}']['loss'])} | "
                f"{fmt(run[f'{group}_naive']['mse'])} | "
                f"{fmt(run[f'{group}_naive_tuned']['mse'])} | "
                f"{fmt(run[f'{group}_{name}']['mse'])} |")
        lines += ['', '| patient | active / image | never active (in '
                  'digit area) | near cutoff | median amp / freq / pdur | '
                  'amp / freq / pdur at max | MSE | + amp noise 0.05 | '
                  'near-cutoff off |', '|---|---|---|---|---|---|---|---|---|']
        for phi, s in run['stimuli'].items():
            p = run['perturbation'][phi]
            lines.append(
                f"| {phi} | {s['active_per_image']:.1f} | "
                f"{s['never_active']} ({s['never_active_in_target_area']}) | "
                f"{100 * s['near_cutoff']:.1f}% | {s['amp_median']:.2f} / "
                f"{s['freq_median']:.0f} / {s['pdur_median']:.2f} | "
                f"{100 * s['amp_at_max']:.0f}% / "
                f"{100 * s['freq_at_max']:.0f}% / "
                f"{100 * s['pdur_at_max']:.0f}% | {p['mse']:.4f} | "
                f"{p['mse_amp_noise_0.05']:.4f} | "
                f"{p['mse_near_cutoff_off']:.4f} |")
        lines.append('')
    if 'amortization_gap' in results:
        lines += [f"## Direct per-image optimization ({names[0]}, 200 "
                  f"digits, MSE)\n", '| patient | learned | direct, from '
                  'learned | direct, all electrodes on |', '|---|---|---|---|']
        for phi, g in results['amortization_gap'].items():
            lines.append(f"| {phi} | {g['learned']:.4f} | "
                         f"{g['direct_from_learned']:.4f} | "
                         f"{g['direct_from_all_on']:.4f} |")
        lines.append('')
    t = results.get('timing', {})
    if t:
        lines += ['## Inference time (ms per batch)\n'] + [
            f"- {k}: {v:.2f}" for k, v in t.items()] + ['']
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
