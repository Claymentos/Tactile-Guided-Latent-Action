"""Les actions latentes des LAM entraînés sur Fractal contiennent-elles les vraies actions du robot ?

Sur des clips de validation de Fractal (épisodes jamais vus à l'entraînement), on prend la dernière transition de
chaque clip (frames 3 -> 4 d'un clip de 5, avec tout le contexte temporel ; une transition différente par clip) et
on prédit la vraie action du robot à partir de chaque représentation :
  - translation de l'effecteur (3), rotation (3) : R² moyen sur les dimensions ;
  - pince (commande absolue ouverte / fermée) : précision équilibrée.

Sondes, toutes séparées par épisode (5 plis, les épisodes du test ne sont jamais vus par la sonde) :
  - linéaire   ridge sur les features standardisées, alpha choisi parmi quelques valeurs (même règle pour toutes les
               représentations) ; intervalle de confiance à 95 % par bootstrap sur les épisodes ;
  - peu d'étiquettes : la même ridge entraînée sur 5 % et 25 % des épisodes d'entraînement seulement ;
  - MLP        2 couches cachées de 256, arrêt sur un jeu de validation interne.

Représentations :
  - références sans apprentissage : image t seule (moyenne par patch, 8 x 10 x 3 : ce qu'on devine de la scène seule),
    différence de pixels t+1 - t (8 x 10 x 3), flot optique Farneback (8 x 10 x 2) ;
  - LAM non entraînés (poids au hasard), avec action globale et avec action par patch : le plancher ;
  - pour chaque run : action globale -> code (one-hot) et latent continu avant quantification ; action par patch ou
    par fenêtre -> carte de codes (one-hot par patch), histogramme des codes, latent continu moyen sur les patchs.

Les mêmes clips servent pour tous les runs.

Usage :
    python eval_fractal.py --data-dir /chemin/vers/rlds [--runs fr_A_readout fr_N_patch_ploss ...] \
        [--num-clips 16000] [--out results/eval_fractal]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf

from eval_lam import encode
from summarize_runs import find_runs

RUNS = ['fr_A_readout', 'fr_A_readout_noemb', 'fr_A_patch', 'fr_A_patch_ploss', 'fr_A_win2_wloss',
        'fr_N_patch', 'fr_N_patch_ploss', 'fr_N_win2_wloss']
ALPHAS = (1e-1, 1e0, 1e1, 1e2, 1e3, 1e4)
FRACTIONS = (0.05, 0.25)
TRANSLATION, ROTATION, GRIPPER = slice(0, 3), slice(3, 6), 6


# ----------------------------------------------------------------------------------------------------------------------
# Runs et modèles
# ----------------------------------------------------------------------------------------------------------------------

def find_checkpoint(name, root):
    """last.ckpt du dossier le plus récent du run (les reprises créent un nouveau dossier)."""
    dirs = [d for d in find_runs([root]).get(name, []) if (d / 'checkpoints' / 'last.ckpt').exists()]
    return dirs[-1] / 'checkpoints' / 'last.ckpt' if dirs else None


def build_model(config_path, checkpoint, device):
    """LAM du model_config.yaml, avec les poids du checkpoint (ou au hasard si checkpoint vaut None)."""
    config = OmegaConf.load(config_path)
    torch.manual_seed(0)
    model = instantiate(config.algo.model)
    step = None
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
        step = int(ckpt.get('global_step', -1))
        state = {k[len('model.'):]: v for k, v in ckpt['state_dict'].items() if k.startswith('model.')}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"[load] clés manquantes : {missing}\n[load] clés inattendues : {unexpected}")
        del ckpt
    return model.to(device).eval(), config, step


# ----------------------------------------------------------------------------------------------------------------------
# Données
# ----------------------------------------------------------------------------------------------------------------------

def collect_clips(config, data_dir, num_clips, batch_size):
    """Clips de validation (images uint8, actions, épisode, rembourrage), lus une fois pour tous les runs."""
    overrides = dict(add_actions=True, batch_size=batch_size, val_shuffle_buffer_size=num_clips)
    if data_dir:
        overrides['data_dir'] = data_dir
    data_module = instantiate(config.data.data_module, **overrides)
    out = {k: [] for k in ('images', 'actions', 'episode', 'pad_mask', 'timestep')}
    count = 0
    for batch in data_module.val_dataloader():
        out['images'].append((batch['images'] * 255).round().to(torch.uint8))
        for k in ('actions', 'episode', 'pad_mask', 'timestep'):
            out[k].append(batch[k])
        count += batch['images'].shape[0]
        if count >= num_clips:
            break
    return {k: torch.cat(v)[:num_clips] for k, v in out.items()}


def last_transitions(clips):
    """Dernière transition de chaque clip, si ses deux frames sont réelles (pas du rembourrage) et différentes."""
    images, pad = clips['images'], clips['pad_mask']
    T = images.shape[1]
    real = pad[:, T - 2] & pad[:, T - 1]
    moved = (images[:, T - 1].int() - images[:, T - 2].int()).abs().flatten(1).amax(1) > 0
    keep = (real & moved).numpy()
    action = clips['actions'][:, T - 2].numpy()                     # l'action prise à la frame T-2 mène à la frame T-1
    return keep, action, clips['episode'].numpy()


# ----------------------------------------------------------------------------------------------------------------------
# Représentations
# ----------------------------------------------------------------------------------------------------------------------

def pooled(x, patch):
    """(N, C, H, W) -> (N, C * H/p * W/p) : moyenne par patch."""
    return F.avg_pool2d(x.float(), patch).flatten(1)


def baseline_features(images, patch):
    T = images.shape[1]
    frame_t, frame_t1 = images[:, T - 2].float() / 255, images[:, T - 1].float() / 255
    feats = {'image t seule (8×10×3)': pooled(frame_t, patch).numpy(),
             'différence de pixels (8×10×3)': pooled(frame_t1 - frame_t, patch).numpy()}
    try:
        import cv2
        flows = []
        for a, b in zip(images[:, T - 2], images[:, T - 1]):
            ga = cv2.cvtColor(a.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2GRAY)
            gb = cv2.cvtColor(b.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2GRAY)
            flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)           # (H, W, 2)
            flows.append(torch.from_numpy(flow).permute(2, 0, 1))
        feats['flot optique (8×10×2)'] = pooled(torch.stack(flows), patch).numpy()
    except ImportError:
        print('[références] OpenCV absent : pas de flot optique')
    return feats


@torch.no_grad()
def lam_features(model, images, device, batch_size):
    """Actions latentes de la dernière transition de chaque clip."""
    codes, latents = [], []
    for i in range(0, images.shape[0], batch_size):
        x = images[i:i + batch_size].to(device).float() / 255
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            enc = encode(model, x)
        codes.append(enc['indices'][:, -1].cpu())
        latent = enc['readout'][:, -1].float()                       # (B, D) ou (B, G, D)
        latents.append((latent.mean(1) if latent.dim() == 3 else latent).cpu())
    codes, latents = torch.cat(codes), torch.cat(latents).numpy()
    K = model.vq.codebook_size
    if codes.dim() == 1:                                             # une action par transition
        return {'code (one-hot)': F.one_hot(codes, K).float().numpy(), 'latent continu': latents}, codes.numpy()
    onehot = F.one_hot(codes, K).float()                             # (N, G, K)
    return {'carte de codes (one-hot par patch)': onehot.flatten(1).numpy(),
            'histogramme des codes': onehot.mean(1).numpy(),
            'latent continu moyen': latents}, codes.numpy()


def codebook_stats(codes, K):
    counts = np.bincount(codes.reshape(-1), minlength=K)
    p = counts / counts.sum()
    nz = p[p > 0]
    return dict(perplexite=float(np.exp(-(nz * np.log(nz)).sum())), codes_utilises=int((p > 1e-3).sum()), K=int(K))


# ----------------------------------------------------------------------------------------------------------------------
# Sondes
# ----------------------------------------------------------------------------------------------------------------------

def episode_folds(groups, k, seed=0):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    rng.shuffle(unique)
    fold_of = {g: i % k for i, g in enumerate(unique)}
    return np.array([fold_of[g] for g in groups])


def r2(Y, P):
    return 1 - ((Y - P) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0).clip(min=1e-12)


def balanced_accuracy(y, score):
    y, p = y > 0.5, score > 0.5
    if y.all() or (~y).all():
        return float('nan')
    return float(((p & y).sum() / y.sum() + (~p & ~y).sum() / (~y).sum()) / 2)


def ridge_oof(X, Y, folds, groups, train_fraction=1.0, seed=0):
    """Prédictions hors-pli d'une ridge. Avec train_fraction < 1, chaque pli n'apprend que sur cette part de ses
    épisodes d'entraînement. Alpha : le meilleur R² moyen hors-pli (même règle pour toutes les représentations)."""
    X, Y = X.astype(np.float64), Y.astype(np.float64)
    rng = np.random.default_rng(seed)
    preds = {a: np.zeros_like(Y) for a in ALPHAS}
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        if train_fraction < 1:
            episodes = np.unique(groups[train])
            kept = rng.choice(episodes, max(2, int(round(train_fraction * len(episodes)))), replace=False)
            train = train & np.isin(groups, kept)
        mx, sx, my = X[train].mean(0), X[train].std(0) + 1e-8, Y[train].mean(0)
        Xtr, Xte = (X[train] - mx) / sx, (X[test] - mx) / sx
        gram, cross = Xtr.T @ Xtr, Xtr.T @ (Y[train] - my)
        eye = np.eye(X.shape[1])
        for a in ALPHAS:
            preds[a][test] = Xte @ np.linalg.solve(gram + a * eye, cross) + my
    best = max(ALPHAS, key=lambda a: r2(Y[:, :6], preds[a][:, :6]).mean())
    return preds[best]


def mlp_oof(X, Y, folds, groups, device, epochs=40, hidden=256, seed=0):
    """Prédictions hors-pli d'un MLP : 6 sorties en régression (MSE), la pince en classification (BCE)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pred = np.zeros_like(Y, dtype=np.float64)
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        episodes = np.unique(groups[train])
        val_eps = rng.choice(episodes, max(1, len(episodes) // 10), replace=False)
        val = train & np.isin(groups, val_eps)
        fit = train & ~val
        # écart-type plancher et valeurs bornées : une colonne one-hot presque jamais active donnerait sinon des
        # entrées énormes sur les rares exemples où elle l'est, et des prédictions absurdes
        mx, sx = X[fit].mean(0), np.maximum(X[fit].std(0), 0.05)
        my, sy = Y[fit, :6].mean(0), Y[fit, :6].std(0) + 1e-8
        to = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
        Xf, Xv, Xt = (to(np.clip((X[m] - mx) / sx, -10, 10)) for m in (fit, val, test))
        Yf, Yv = to((Y[fit, :6] - my) / sy), to((Y[val, :6] - my) / sy)
        Gf, Gv = to(Y[fit, GRIPPER] > 0.5), to(Y[val, GRIPPER] > 0.5)
        net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                            nn.Linear(hidden, 7)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_of = lambda out, y, g: F.mse_loss(out[:, :6], y) + F.binary_cross_entropy_with_logits(out[:, 6], g)
        best, best_state = np.inf, None
        for _ in range(epochs):
            net.train()
            for idx in torch.randperm(Xf.shape[0], device=device).split(512):
                opt.zero_grad()
                loss_of(net(Xf[idx]), Yf[idx], Gf[idx]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = loss_of(net(Xv), Yv, Gv).item()
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
        net.load_state_dict(best_state)
        with torch.no_grad():
            out = net(Xt).cpu().numpy()
        pred[test, :6] = out[:, :6] * sy + my
        pred[test, GRIPPER] = 1 / (1 + np.exp(-out[:, 6]))
    return pred


def bootstrap_r2(Y, P, groups, n=500, seed=0):
    """Intervalle à 95 % du R² moyen, en tirant les épisodes avec remise."""
    rng = np.random.default_rng(seed)
    episodes = np.unique(groups)
    index_of = [np.flatnonzero(groups == e) for e in episodes]
    scores = []
    for _ in range(n):
        idx = np.concatenate([index_of[i] for i in rng.integers(0, len(episodes), len(episodes))])
        scores.append(r2(Y[idx], P[idx]).mean())
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def evaluate(X, Y, folds, groups, device):
    res = {'dim': int(X.shape[1])}
    lin = ridge_oof(X, Y, folds, groups)
    res['lin'] = dict(translation=float(r2(Y[:, TRANSLATION], lin[:, TRANSLATION]).mean()),
                      rotation=float(r2(Y[:, ROTATION], lin[:, ROTATION]).mean()),
                      pince=balanced_accuracy(Y[:, GRIPPER], lin[:, GRIPPER]),
                      translation_ic=bootstrap_r2(Y[:, TRANSLATION], lin[:, TRANSLATION], groups),
                      rotation_ic=bootstrap_r2(Y[:, ROTATION], lin[:, ROTATION], groups),
                      par_dimension=[float(v) for v in r2(Y[:, :6], lin[:, :6])])
    for frac in FRACTIONS:
        p = ridge_oof(X, Y, folds, groups, train_fraction=frac)
        res[f'lin_{int(frac * 100)}%'] = dict(translation=float(r2(Y[:, TRANSLATION], p[:, TRANSLATION]).mean()),
                                              rotation=float(r2(Y[:, ROTATION], p[:, ROTATION]).mean()))
    mlp = mlp_oof(X, Y, folds, groups, device)
    res['mlp'] = dict(translation=float(r2(Y[:, TRANSLATION], mlp[:, TRANSLATION]).mean()),
                      rotation=float(r2(Y[:, ROTATION], mlp[:, ROTATION]).mean()),
                      pince=balanced_accuracy(Y[:, GRIPPER], mlp[:, GRIPPER]))
    return res


# ----------------------------------------------------------------------------------------------------------------------
# Rapport
# ----------------------------------------------------------------------------------------------------------------------

def write_report(summary, out):
    fmt = lambda v: '–' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.3f}'
    ic = lambda v, c: f"{fmt(v)} [{c[0]:.2f}, {c[1]:.2f}]"
    lines = ['# Sondes vers les vraies actions du robot (Fractal)', '',
             f"{summary['transitions']} transitions de validation, {summary['episodes']} épisodes jamais vus à "
             f"l'entraînement, {summary['folds']} plis par épisode. Généré par `eval_fractal.py` le {summary['date']}.", '',
             "R² : 1 = l'action est entièrement prédite, 0 = pas mieux que la moyenne. Pince : précision équilibrée "
             "(0,5 = hasard). Entre crochets : intervalle à 95 % (bootstrap sur les épisodes).", '',
             '| représentation | dim | R² translation (lin.) | R² rotation (lin.) | pince (lin.) | R² transl. 5 % | '
             'R² transl. 25 % | R² translation (MLP) | R² rotation (MLP) | pince (MLP) |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for group, entries in summary['resultats'].items():
        lines.append(f'| **{group}** | | | | | | | | | |')
        for name, r in entries.items():
            lin, mlp = r['lin'], r['mlp']
            lines.append(f"| {name} | {r['dim']} | {ic(lin['translation'], lin['translation_ic'])} | "
                         f"{ic(lin['rotation'], lin['rotation_ic'])} | {fmt(lin['pince'])} | "
                         f"{fmt(r['lin_5%']['translation'])} | {fmt(r['lin_25%']['translation'])} | "
                         f"{fmt(mlp['translation'])} | {fmt(mlp['rotation'])} | {fmt(mlp['pince'])} |")
    lines += ['', '## Runs', '', '| run | checkpoint (pas) | perplexité du codebook | codes utilisés |', '|---|---|---|---|']
    for name, info in summary['runs'].items():
        lines.append(f"| `{name}` | {info['pas']} | {info['perplexite']:.2f} | {info['codes_utilises']} / {info['K']} |")
    lines += ['', "Lecture : une action latente n'apporte quelque chose que si elle bat la différence de pixels et le "
              "flot optique, et nettement l'image t seule (ce que la scène seule laisse deviner de l'action). Les "
              "cartes par patch ont bien plus de dimensions qu'un code global : les comparer aux références de même "
              "taille (8×10)."]
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', default=RUNS)
    p.add_argument('--runs-root', default='runs')
    p.add_argument('--data-dir', default=None)
    p.add_argument('--num-clips', type=int, default=16000)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--random-global', default='fr_A_readout', help='run dont la config sert au LAM non entraîné (action globale)')
    p.add_argument('--random-patch', default='fr_A_patch', help='idem, action par patch')
    p.add_argument('--out', default='results/eval_fractal')
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = {n: find_checkpoint(n, args.runs_root) for n in args.runs}
    for n, c in checkpoints.items():
        print(f'{n}: {c}')
    checkpoints = {n: c for n, c in checkpoints.items() if c is not None}
    assert checkpoints, 'aucun checkpoint trouvé'

    t0 = time.time()
    first_config = OmegaConf.load(next(iter(checkpoints.values())).parent / 'model_config.yaml')
    clips = collect_clips(first_config, args.data_dir, args.num_clips, args.batch_size)
    keep, actions, episodes = last_transitions(clips)
    images = clips['images'][torch.from_numpy(keep)]
    Y, groups = actions[keep].astype(np.float64), episodes[keep]
    del clips
    folds = episode_folds(groups, args.folds)
    patch = first_config.algo.feature_extractor.model.patch_size
    print(f'{len(Y)} transitions, {len(np.unique(groups))} épisodes ({time.time() - t0:.0f} s)')

    results = {'références': {}}
    for name, X in baseline_features(images, patch).items():
        results['références'][name] = evaluate(X, Y, folds, groups, device)
        print(name, results['références'][name]['lin'])
    for label, run in (('LAM non entraîné, action globale', args.random_global),
                       ('LAM non entraîné, action par patch', args.random_patch)):
        if run in checkpoints:
            model, _, _ = build_model(checkpoints[run].parent / 'model_config.yaml', None, device)
            feats, _ = lam_features(model, images, device, args.batch_size)
            for rep, X in feats.items():
                results['références'][f'{label} : {rep}'] = evaluate(X, Y, folds, groups, device)
            del model

    runs_info = {}
    for name, ckpt in checkpoints.items():
        model, _, step = build_model(ckpt.parent / 'model_config.yaml', ckpt, device)
        feats, codes = lam_features(model, images, device, args.batch_size)
        runs_info[name] = dict(pas=step, checkpoint=str(ckpt), **codebook_stats(codes, model.vq.codebook_size))
        results[f'`{name}`'] = {rep: evaluate(X, Y, folds, groups, device) for rep, X in feats.items()}
        print(name, {rep: r['lin'] for rep, r in results[f'`{name}`'].items()})
        del model
        torch.cuda.empty_cache()

    summary = dict(date=time.strftime('%Y-%m-%d %H:%M'), transitions=int(len(Y)), episodes=int(len(np.unique(groups))),
                   folds=args.folds, runs=runs_info, resultats=results)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print('\n'.join(write_report(summary, out)))
    print(f'terminé en {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
