"""Train the deep stimulus encoder offline.

Usage, from this directory::

    python train.py --out RUN_DIR [--seed 0] [--epochs 40] [--beta 2.5e-5]

Writes ``RUN_DIR/checkpoint.pt`` (encoder weights and configuration) and
``RUN_DIR/history.json`` (per-epoch losses, stimulus statistics, timing).
Every training digit is paired with a patient drawn uniformly from
``dse.TRAIN_PATIENTS``; the phosphene model stays fixed. Electrodes below the
amplitude cutoff get a surrogate gradient (``dse.surrogate_percept``) unless
``--no-surrogate`` is given. After every epoch, ``--n-val`` of the last 5,000
MNIST training digits are evaluated on every patient.
"""
import argparse
import json
import os
import platform
import subprocess
import time

import numpy as np
import torch

import pulse2percept as p2p
import dse


def _git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True,
            cwd=os.path.dirname(os.path.abspath(__file__))).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(device):
    """Return dependency versions and hardware."""
    env = {'python': platform.python_version(), 'torch': torch.__version__,
           'numpy': np.__version__, 'pulse2percept': p2p.__version__,
           'git_commit': _git_commit(), 'device': str(device)}
    if device.type == 'cuda':
        env['gpu'] = torch.cuda.get_device_name(device)
        env['cuda'] = torch.version.cuda
    return env


def stimulus_stats(amp, freq, pdur, cutoff):
    """Return activity and bound-saturation fractions of a stimulus batch."""
    active = amp > cutoff
    n_active = active.sum().clamp(min=1)

    def at_bound(value, lo, hi):
        # Within 1% of the range of either bound, on active electrodes:
        tol = 0.01 * (hi - lo)
        near = (value < lo + tol) | (value > hi - tol)
        return float((near & active).sum() / n_active)

    return {
        'active': float(active.float().mean()),
        # Amplitudes just above the cutoff, where brightness jumps from 0:
        'near_cutoff': float(((amp > cutoff) & (amp < cutoff + 0.1)).sum() /
                             n_active),
        'amp_at_bound': at_bound(amp, *dse.AMP_RANGE),
        'freq_at_bound': at_bound(freq, *dse.FREQ_RANGE),
        'pdur_at_bound': at_bound(pdur, *dse.PDUR_RANGE),
    }


@torch.no_grad()
def validate(encoder, patients, targets, which, vgg, beta, batch_size=500):
    """Return mean loss terms and stimulus statistics over every target on
    every patient in ``which``."""
    encoder.eval()
    sums, stats, n = {'loss': 0., 'mse': 0., 'vgg': 0.}, [], 0
    ever_active = torch.zeros(len(patients.electrode_names), dtype=torch.bool,
                              device=targets.device)
    cutoff = patients.models[0].spatial.amp_cutoff
    for i in which:
        for t in targets.split(batch_size):
            index = torch.full((len(t),), i, device=t.device)
            amp, freq, pdur = encoder(t, patients.phi(index))
            terms = dse.perceptual_loss(
                t, patients(amp, freq, pdur, index), vgg, beta)
            for key, value in zip(sums, terms):
                sums[key] += float(value.sum())
            n += len(t)
            ever_active |= (amp > cutoff).any(0)
            stats.append(stimulus_stats(amp, freq, pdur, cutoff))
    encoder.train()
    out = {k: v / n for k, v in sums.items()}
    out.update({k: float(np.mean([s[k] for s in stats])) for k in stats[0]})
    out['never_active'] = int((~ever_active).sum())
    return out


@torch.no_grad()
def naive_loss(patients, targets, which, vgg, beta, batch_size=500):
    """Return the mean naive-encoder loss terms over patients ``which``."""
    naive = dse.NaiveEncoder(patients.models[0]).to(targets.device)
    sums, n = np.zeros(3), 0
    for i in which:
        for t in targets.split(batch_size):
            index = torch.full((len(t),), i, device=t.device)
            terms = dse.perceptual_loss(
                t, patients(*naive(t), index), vgg, beta)
            sums += [float(v.sum()) for v in terms]
            n += len(t)
    return dict(zip(('loss', 'mse', 'vgg'), sums / n))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--beta', type=float, default=2.5e-5,
                        help='VGG weight; 0 trains on pixelwise MSE only')
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--n-val', type=int, default=1000,
                        help='validation digits evaluated after every epoch')
    parser.add_argument('--no-surrogate', dest='surrogate',
                        action='store_false',
                        help='no gradient below the amplitude cutoff')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rng = torch.Generator(device=device).manual_seed(args.seed)

    train = dse.mnist_targets(dse.load_mnist('train')[0]).to(device)
    val = dse.mnist_targets(dse.load_mnist('val')[0][:args.n_val]).to(device)
    patients = dse.Patients(dse.TRAIN_PATIENTS + dse.TEST_PATIENTS).to(device)
    seen = range(len(dse.TRAIN_PATIENTS))
    unseen = range(len(dse.TRAIN_PATIENTS), len(patients.phis))
    vgg = dse.VGGFeatures().to(device) if args.beta > 0 else None

    encoder = dse.StimulusEncoder(width=args.width).to(device)
    n_params = sum(p.numel() for p in encoder.parameters())
    optimizer = torch.optim.Adam(encoder.parameters(), lr=args.lr)
    steps_per_epoch = len(train) // args.batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * steps_per_epoch)

    history = {
        'args': vars(args), 'environment': environment(device),
        'n_params': n_params, 'n_train': len(train), 'n_val': len(val),
        'train_patients': dse.TRAIN_PATIENTS,
        'test_patients': dse.TEST_PATIENTS,
        'naive_val_seen': naive_loss(patients, val, seen, vgg, args.beta),
        'naive_val_unseen': naive_loss(patients, val, unseen, vgg,
                                       args.beta),
        'epochs': []}
    print(f"{n_params:,} parameters; naive val loss "
          f"{history['naive_val_seen']['loss']:.4f} (seen), "
          f"{history['naive_val_unseen']['loss']:.4f} (held out)")
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    for epoch in range(args.epochs):
        t_epoch = time.perf_counter()
        order = torch.randperm(len(train), device=device, generator=rng)
        sums = np.zeros(3)
        for step in range(steps_per_epoch):
            t = train[order[step * args.batch_size:
                            (step + 1) * args.batch_size]]
            index = torch.randint(len(seen), (len(t),), device=device,
                                  generator=rng)
            amp, freq, pdur = encoder(t, patients.phi(index))
            if args.surrogate:
                percept = dse.surrogate_percept(patients, amp, freq, pdur,
                                                index)
            else:
                percept = patients(amp, freq, pdur, index)
            terms = dse.perceptual_loss(t, percept, vgg, args.beta)
            optimizer.zero_grad()
            terms[0].mean().backward()
            optimizer.step()
            scheduler.step()
            sums += [float(v.mean()) for v in terms]
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        train_time = time.perf_counter() - t_epoch
        record = {'epoch': epoch + 1, 'train_seconds': train_time,
                  'lr': scheduler.get_last_lr()[0],
                  'train': dict(zip(('loss', 'mse', 'vgg'),
                                    sums / steps_per_epoch)),
                  'val_seen': validate(encoder, patients, val, seen, vgg,
                                       args.beta),
                  'val_unseen': validate(encoder, patients, val, unseen, vgg,
                                         args.beta)}
        history['epochs'].append(record)
        print(f"epoch {epoch + 1:3d}  train {record['train']['loss']:.4f}  "
              f"val {record['val_seen']['loss']:.4f} (seen)  "
              f"{record['val_unseen']['loss']:.4f} (held out)  "
              f"active {record['val_seen']['active']:.2f}  "
              f"never active {record['val_seen']['never_active']}  "
              f"{train_time:.1f} s", flush=True)

    history['train_seconds'] = time.perf_counter() - t_start
    if device.type == 'cuda':
        history['peak_gpu_bytes'] = torch.cuda.max_memory_allocated(device)
    path = os.path.join(args.out, 'checkpoint.pt')
    # CPU tensors load without a GPU:
    state = {k: v.cpu() for k, v in encoder.state_dict().items()}
    torch.save({'state_dict': state,
                'config': {'width': args.width,
                           'train_patients': dse.TRAIN_PATIENTS,
                           'grid': dse.GRID, 'amp_range': dse.AMP_RANGE,
                           'freq_range': dse.FREQ_RANGE,
                           'pdur_range': dse.PDUR_RANGE,
                           'phi_range': dse.PHI_RANGE,
                           'seed': args.seed, 'beta': args.beta}}, path)
    history['checkpoint_bytes'] = os.path.getsize(path)
    with open(os.path.join(args.out, 'history.json'), 'w') as f:
        json.dump(history, f, indent=1)
    print(f"Saved {path} ({history['checkpoint_bytes'] / 1e6:.1f} MB) after "
          f"{history['train_seconds'] / 60:.1f} min")


if __name__ == '__main__':
    main()
