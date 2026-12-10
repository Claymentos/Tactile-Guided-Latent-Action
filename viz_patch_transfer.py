"""Que fait l'action d'un patch quand on la place sur un autre patch ? (LAM avec action_per_patch, Fractal ou autre RLDS)

Pour chaque clip de validation, on prend la transition t -> t+1 qui change le plus, et :
  - la source s : le patch (ou la fenêtre, avec action_window) qui change le plus et dont le code n'est pas le code de
    fond (le code le plus fréquent de la transition, a priori « rien ne bouge ici ») ;
  - « sans action » : la transition décodée avec le code de fond à la place du code de s ;
  - « déplacée en j » : le code de s retiré de s et posé sur un patch cible j ; l'effet de l'action en j est
    |prédiction déplacée - prédiction sans action|, à comparer au vrai changement autour de s.
  - dictionnaire : chaque code k du codebook posé seul au centre d'une carte remplie du code de fond, pour voir ce que
    chaque code produit sur une même image.

Seule l'action de la transition t est modifiée ; le décodeur reçoit les vraies frames comme à l'entraînement.

Mesures (summary.json / summary.md), par clip puis en moyenne :
  - localisation   part de l'effet (somme des |Δ| en pixels) qui tombe dans la cible j et ses voisins immédiats :
                   proche de 1 = l'action agit là où on la pose ; faible = elle agit ailleurs (ou partout)
  - reste_en_s     part de l'effet qui tombe encore autour de la source s : élevé = le décodeur ignore la position de
                   l'action, c'est l'image qui décide où se fait le changement
  - effet_relatif  énergie de l'effet en j / énergie de l'effet de l'action à sa vraie place (en s) : ~1 = l'action
                   produit autant de changement ailleurs ; ~0 = elle ne fait rien hors de son contexte

Usage :
    python viz_patch_transfer.py --checkpoint <run>/checkpoints/last.ckpt \
        --data-dir /chemin/vers/rlds [--num-clips 6] [--out results/patch_transfer/<run>]
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from hydra.utils import instantiate

from eval_lam import encode, load_model
from lam.metrics import _decode


def window_size_px(model):
    fe = model.feature_extractor
    wh, ww = model.action_window
    return fe.patch_height * wh, fe.patch_width * ww


def window_map(pixels, model):
    """(..., C, H, W) -> (..., gh, gw) : moyenne de |pixels| par fenêtre d'action."""
    ph, pw = window_size_px(model)
    x = pixels.abs().float().mean(-3)
    lead = x.shape[:-2]
    x = torch.nn.functional.avg_pool2d(x.reshape(-1, 1, *x.shape[-2:]), (ph, pw))
    return x.reshape(*lead, *model.window_grid)


def neighbourhood(index, grid, radius=1):
    gh, gw = grid
    r, c = divmod(index, gw)
    mask = np.zeros(grid, dtype=bool)
    mask[max(r - radius, 0):r + radius + 1, max(c - radius, 0):c + radius + 1] = True
    return mask


def share(effect_map, mask):
    total = effect_map.sum()
    return float(effect_map[mask].sum() / total) if total > 0 else float('nan')


def pick_targets(source, change, grid, n):
    """n cibles éloignées de la source, prises parmi les fenêtres qui bougent peu, réparties sur l'image."""
    gh, gw = grid
    anchors = [(gh // 4, gw // 4), (gh // 4, (3 * gw) // 4), ((3 * gh) // 4, gw // 4), ((3 * gh) // 4, (3 * gw) // 4),
               (gh // 2, gw // 2), (0, 0), (gh - 1, gw - 1), (0, gw - 1), (gh - 1, 0)]
    calm = (change <= np.quantile(change, 0.5)).reshape(grid)
    near_source = neighbourhood(source, grid, radius=1)
    targets = []
    for r, c in anchors:
        # la fenêtre calme, hors du voisinage de la source, la plus proche de l'ancre
        best, best_d = None, None
        for i in range(gh * gw):
            rr, cc = divmod(i, gw)
            if near_source[rr, cc] or not calm[rr, cc] or i in targets:
                continue
            d = (rr - r) ** 2 + (cc - c) ** 2
            if best_d is None or d < best_d:
                best, best_d = i, d
        if best is not None:
            targets.append(best)
        if len(targets) == n:
            break
    return targets


def draw_box(ax, index, model, color, lw=2):
    ph, pw = window_size_px(model)
    r, c = divmod(index, model.window_grid[1])
    ax.add_patch(Rectangle((c * pw - 0.5, r * ph - 0.5), pw, ph, fill=False, edgecolor=color, linewidth=lw))


def to_img(x):
    return x.float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def decode_variants(model, enc, b, t, codes_list):
    """Décode le clip b en remplaçant les codes de la transition t par chacune des cartes de codes (G,) de codes_list.
    Renvoie les images prédites de la frame t+1 : (N, C, H, W)."""
    N = len(codes_list)
    features = enc['features'][b:b + 1, :-1].expand(N, -1, -1, -1)
    tokens = enc['tokens'][b:b + 1].expand(N, -1, -1, -1).clone()
    codes = torch.stack(codes_list).to(tokens.device)                                      # (N, G)
    tokens[:, t] = model.vq.dequantize(codes).to(tokens.dtype)
    registers = enc['register_readouts']
    registers = registers[b:b + 1].expand(N, -1, -1, -1) if registers is not None else None
    predicted = _decode(model, features, tokens, registers)                                # (N, T-1, P, D)
    return model.feature_extractor._post_process(predicted[:, t:t + 1])[:, 0]


@torch.no_grad()
def analyse_clip(model, images, enc, b, args):
    K = model.vq.codebook_size
    grid = model.window_grid
    G = grid[0] * grid[1]
    frames = images[b]                                                                     # (T, C, H, W)
    real = (frames[1:] - frames[:-1])                                                      # (T-1, C, H, W)
    change = window_map(real, model).flatten(1).cpu().numpy()                              # (T-1, G)
    t = int(change.sum(1).argmax())
    codes = enc['indices'][b, t].reshape(G).cpu()
    background = int(torch.bincount(codes, minlength=K).argmax())
    order = np.argsort(-change[t])
    candidates = [int(i) for i in order if int(codes[i]) != background]
    if not candidates:
        return None                                                                        # tout est au code de fond
    s = candidates[0]
    k_s = int(codes[s])
    targets = pick_targets(s, change[t], grid, args.num_targets)

    without = codes.clone(); without[s] = background
    moved = []
    for j in targets:
        m = without.clone(); m[j] = k_s
        moved.append(m)
    centre = (grid[0] // 2) * grid[1] + grid[1] // 2
    flat = torch.full((G,), background, dtype=codes.dtype)
    dictionary = []
    for k in range(K):
        d = flat.clone(); d[centre] = k
        dictionary.append(d)
    preds = decode_variants(model, enc, b, t, [codes, without] + moved + [flat] + dictionary)
    inferred, removed = preds[0], preds[1]
    moved_preds = preds[2:2 + len(targets)]
    flat_pred = preds[2 + len(targets)]
    dict_preds = preds[3 + len(targets):]

    own_effect = window_map(inferred - removed, model).cpu().numpy()                       # l'action à sa vraie place
    own_energy = own_effect.sum()
    stats = []
    for j, p in zip(targets, moved_preds):
        effect = window_map(p - removed, model).cpu().numpy()
        stats.append(dict(cible=j, localisation=share(effect, neighbourhood(j, grid)),
                          reste_en_s=share(effect, neighbourhood(s, grid)),
                          effet_relatif=float(effect.sum() / own_energy) if own_energy > 0 else float('nan')))
    return dict(t=t, source=s, code_source=k_s, code_fond=background, targets=targets, frames=frames[t:t + 2].cpu(),
                real=real[t].cpu(), codes=codes.reshape(grid).numpy(), inferred=inferred.cpu(), removed=removed.cpu(),
                moved=moved_preds.cpu(), dict_preds=dict_preds.cpu(), flat=flat_pred.cpu(), centre=centre,
                own_effect_share_s=share(own_effect, neighbourhood(s, grid)), stats=stats)


def figure_clip(r, model, path, title):
    n = len(r['targets'])
    cols = max(6, 2 * n)
    fig, axes = plt.subplots(2, cols, figsize=(2.6 * cols, 5.6))
    for ax in axes.flat:
        ax.axis('off')
    K = model.vq.codebook_size
    ph, pw = window_size_px(model)
    heat = lambda x: x.abs().float().mean(0).numpy()
    vmax = max(heat(r['real']).max(), 1e-6)

    a = axes[0]
    a[0].imshow(to_img(r['frames'][0])); a[0].set_title('frame t')
    a[1].imshow(to_img(r['frames'][1])); a[1].set_title('frame t+1')
    a[2].imshow(heat(r['real']), cmap='magma', vmin=0, vmax=vmax); a[2].set_title('|vrai changement|')
    a[3].imshow(np.kron(r['codes'], np.ones((ph, pw))), cmap='tab10', vmin=-0.5, vmax=9.5)
    a[3].set_title(f"codes (fond = {r['code_fond']})")
    a[4].imshow(to_img(r['inferred'])); a[4].set_title('codes inférés')
    a[5].imshow(to_img(r['removed'])); a[5].set_title(f"sans le code {r['code_source']} en s")
    for ax in (a[0], a[2], a[3], a[4]):
        draw_box(ax, r['source'], model, 'cyan')
    effect_vmax = max(max(heat(p - r['removed']).max() for p in r['moved']), heat(r['inferred'] - r['removed']).max(), 1e-6)
    for i, (j, p, st) in enumerate(zip(r['targets'], r['moved'], r['stats'])):
        ax_img, ax_eff = axes[1, 2 * i], axes[1, 2 * i + 1]
        ax_img.imshow(to_img(p)); ax_img.set_title(f'code {r["code_source"]} posé en j')
        ax_eff.imshow(heat(p - r['removed']), cmap='magma', vmin=0, vmax=effect_vmax)
        ax_eff.set_title(f"effet : loc {st['localisation']:.2f}, en s {st['reste_en_s']:.2f}", fontsize=8)
        for ax in (ax_img, ax_eff):
            draw_box(ax, j, model, 'lime')
            draw_box(ax, r['source'], model, 'cyan', lw=1)
    fig.suptitle(f"{title} — cyan : source s, vert : cible j ; effet = |prédiction - prédiction sans l'action|", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def figure_dictionary(results, model, path, title):
    K = model.vq.codebook_size
    rows = len(results)
    fig, axes = plt.subplots(rows, K + 1, figsize=(2.2 * (K + 1), 2.0 * rows), squeeze=False)
    heat = lambda x: x.abs().float().mean(0).numpy()
    for i, r in enumerate(results):
        axes[i, 0].imshow(to_img(r['frames'][0])); axes[i, 0].set_ylabel(f"fond {r['code_fond']}")
        vmax = max(max(heat(p - r['flat']).max() for p in r['dict_preds']), 1e-6)
        for k, p in enumerate(r['dict_preds']):
            ax = axes[i, k + 1]
            ax.imshow(heat(p - r['flat']), cmap='magma', vmin=0, vmax=vmax)
            draw_box(ax, r['centre'], model, 'lime', lw=1)
            if i == 0:
                ax.set_title(f'code {k}' + (' (fond)' if k == r['code_fond'] else ''), fontsize=9)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{title} — effet de chaque code posé seul au centre (vert), le reste au code de fond", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--config', default=None, help='model_config.yaml (défaut : à côté du checkpoint)')
    p.add_argument('--data-dir', default=None, help='dossier RLDS (data.data_module.data_dir)')
    p.add_argument('--num-clips', type=int, default=6)
    p.add_argument('--num-targets', type=int, default=4)
    p.add_argument('--val-buffer', type=int, default=512, help='frames lues pour la validation (petit = rapide)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--name', default=None, help='nom affiché (défaut : nom du dossier du run)')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, config = load_model(args.checkpoint, args.config, device)
    assert getattr(model, 'action_per_patch', False), "il faut un LAM avec action_per_patch=True"
    name = args.name or Path(args.checkpoint).resolve().parents[1].name
    out = Path(args.out or f'results/patch_transfer/{name}')
    out.mkdir(parents=True, exist_ok=True)

    overrides = dict(batch_size=max(args.num_clips * 2, 8), val_shuffle_buffer_size=args.val_buffer)
    if args.data_dir:
        overrides['data_dir'] = args.data_dir
    data_module = instantiate(config.data.data_module, **overrides)
    batch = next(iter(data_module.val_dataloader()))
    images = batch['images'].to(device)

    enc = encode(model, images)
    results = []
    for b in range(images.shape[0]):
        r = analyse_clip(model, images, enc, b, args)
        if r is not None:
            results.append(r)
        if len(results) == args.num_clips:
            break

    for i, r in enumerate(results):
        figure_clip(r, model, out / f'clip_{i}.png', f'{name}, clip {i}')
    figure_dictionary(results, model, out / 'dictionnaire_codes.png', name)

    mean = lambda key: float(np.nanmean([st[key] for r in results for st in r['stats']]))
    summary = dict(run=name, checkpoint=str(args.checkpoint), clips=len(results),
                   localisation=mean('localisation'), reste_en_s=mean('reste_en_s'), effet_relatif=mean('effet_relatif'),
                   effet_propre_autour_de_s=float(np.nanmean([r['own_effect_share_s'] for r in results])),
                   par_clip=[dict(t=r['t'], source=r['source'], code_source=r['code_source'], code_fond=r['code_fond'],
                                  effet_propre_autour_de_s=r['own_effect_share_s'], cibles=r['stats']) for r in results])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    lines = [f"# Transfert d'action entre patchs : `{name}`", '',
             f"{len(results)} clips de validation, {args.num_targets} cibles par clip.", '',
             '| mesure | valeur |', '|---|---|',
             f"| effet de l'action à sa place, part autour de s | {summary['effet_propre_autour_de_s']:.2f} |",
             f"| localisation de l'effet autour de la cible j | {summary['localisation']:.2f} |",
             f"| part de l'effet restée autour de s | {summary['reste_en_s']:.2f} |",
             f"| énergie de l'effet en j / à sa place | {summary['effet_relatif']:.2f} |", '',
             'Figures : ' + ', '.join(f'`clip_{i}.png`' for i in range(len(results))) + ', `dictionnaire_codes.png`.']
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
