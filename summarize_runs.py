"""Rassemble les résultats de plusieurs entraînements dans un seul document Markdown, sans wandb.

Chaque run lancé par train.py écrit, dans <save_dir>/wandb/<run>/ :
  checkpoints/model_config.yaml   la config complète (dont trainer.logger.name, le nom du run)
  metrics/metrics.csv             toutes les métriques loggées (CSVLogger ajouté dans train.py)

    python summarize_runs.py --runs fr_A_readout fr_N_patch ... --out results/fractal_ablations.md
    python summarize_runs.py --prefix fr_ --out results/fractal_ablations.md     # tous les runs dont le nom commence par fr_

Le document contient : le tableau des réglages de chaque run, un tableau comparatif des métriques clés à la dernière
validation, puis une section par run avec l'évolution des métriques clés et toutes les métriques de validation finales.
Un run repris depuis un checkpoint (checkpoint_path=...) écrit dans un nouveau dossier sous le même nom : tous les
dossiers d'un même nom sont fusionnés, dans l'ordre chronologique (au même pas, c'est le plus récent qui l'emporte), et la
config est celle du plus récent.
"""
import argparse
import csv
import datetime
import math
from pathlib import Path

from omegaconf import OmegaConf

# Métriques mises en avant (si présentes) : (colonne, libellé, sens du meilleur)
KEY_METRICS = [
    ("val/recon_loss", "recon (val)", "min"),
    ("val/recon_loss_full", "recon image entière (val)", "min"),
    ("val/change_frac", "frac. patchs qui changent", None),
    ("val/cycle/hausse_relative", "cycle : hausse relative", "min"),
    ("val/cycle/accord_des_codes", "cycle : accord des codes", "max"),
    ("val/cycle/accord_des_codes_hasard", "accord au hasard", None),
    ("val/cycle/psnr_origine", "PSNR (dB)", "max"),
    ("val/commit_loss", "commit (val)", None),
]

# Réglages qui distinguent les ablations : (chemin dans la config, libellé)
SETTINGS = [
    ("algo.model.encoder.use_spatial_attention", "attention spatiale"),
    ("algo.model.encoder.use_spatial_pos_embedding", "embedding spatial"),
    ("algo.model.action_per_patch", "action par patch"),
    ("algo.model.action_window", "fenêtre"),
    ("algo.model.recon_change_threshold", "seuil de loss"),
    ("algo.quantization.vq.model.codebook_size", "codes"),
    ("trainer.max_steps", "max_steps"),
]


def find_runs(roots):
    """{nom du run: [dossiers, du plus ancien au plus récent]} pour tous les runs trouvés sous les dossiers donnés."""
    runs = {}
    for root in roots:
        for cfg_path in Path(root).glob("**/checkpoints/model_config.yaml"):
            run_dir = cfg_path.parent.parent
            if run_dir.is_symlink() or "latest-run" in run_dir.parts:     # wandb/latest-run pointe vers un autre run
                continue
            try:
                name = OmegaConf.select(OmegaConf.load(cfg_path), "trainer.logger.name")
            except Exception:
                continue
            if name:
                runs.setdefault(name, []).append(run_dir)
    return {name: sorted(dirs, key=lambda d: d.stat().st_mtime) for name, dirs in runs.items()}


def read_metrics(run_dir):
    """Lignes de metrics.csv, avec les cellules vides retirées et les nombres convertis."""
    path = run_dir / "metrics" / "metrics.csv"
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            clean = {}
            for k, v in row.items():
                if v in ("", None):
                    continue
                try:
                    clean[k] = float(v)
                except ValueError:
                    clean[k] = v
            rows.append(clean)
    return rows


def fmt(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, float):
        if x == int(x) and abs(x) >= 1:
            return str(int(x))
        return f"{x:.4g}"
    return str(x)


def setting(cfg, key):
    value = OmegaConf.select(cfg, key)
    if key.endswith("action_window") and not OmegaConf.select(cfg, "algo.model.action_per_patch"):
        return "–"
    if OmegaConf.is_list(value):
        value = "×".join(str(v) for v in value)
    elif key.endswith("action_window") and value is not None:
        value = f"{value}×{value}"
    return {True: "oui", False: "non", None: "–"}.get(value, value) if isinstance(value, (bool, type(None))) else value


def summarize(name, run_dirs):
    cfg = OmegaConf.load(run_dirs[-1] / "checkpoints" / "model_config.yaml")
    rows = [r for d in run_dirs for r in read_metrics(d)]       # ordre chronologique : le plus récent écrase au même pas
    val_rows = [r for r in rows if any(k.startswith("val/") for k in r)]
    # une validation peut être répartie sur plusieurs lignes du CSV au même pas : on fusionne par pas
    by_step = {}
    for r in val_rows:
        by_step.setdefault(int(r.get("step", -1)), {}).update({k: v for k, v in r.items() if k.startswith("val/")})
    steps = sorted(by_step)
    last_train_step = max((int(r["step"]) for r in rows if "step" in r), default=None)
    ckpts = [p for d in run_dirs for p in sorted((d / "checkpoints").glob("*.ckpt"))]
    return dict(name=name, dirs=run_dirs, cfg=cfg, steps=steps, val=by_step, last=by_step[steps[-1]] if steps else {},
                last_train_step=last_train_step, ckpts=ckpts)


def write_markdown(results, out, title):
    lines = [f"# {title}", "", f"Généré par `summarize_runs.py` le {datetime.datetime.now():%Y-%m-%d %H:%M}.", ""]

    lines += ["## Réglages", "", "| run | " + " | ".join(l for _, l in SETTINGS) + " |",
              "|---" * (len(SETTINGS) + 1) + "|"]
    for r in results:
        lines.append(f"| `{r['name']}` | " + " | ".join(str(setting(r['cfg'], k)) for k, _ in SETTINGS) + " |")

    present = [m for m in KEY_METRICS if any(m[0] in r["last"] for r in results)]
    lines += ["", "## Comparaison à la dernière validation", "",
              "Cycle : hausse relative 0 = l'action transférée d'un clip à l'autre reproduit le mouvement, "
              "1 = pas mieux que des codes au hasard.", "",
              "| run | pas (dernière val.) | " + " | ".join(l for _, l, _ in present) + " |",
              "|---" * (len(present) + 2) + "|"]
    for r in results:
        step = r["steps"][-1] if r["steps"] else None
        lines.append(f"| `{r['name']}` | {fmt(step)} | " + " | ".join(fmt(r["last"].get(k)) for k, _, _ in present) + " |")
    lines.append("")
    for key, label, best in present:
        if best is None:
            continue
        vals = [(r["last"][key], r["name"]) for r in results if key in r["last"] and not math.isnan(r["last"][key])]
        if vals:
            v, n = (min if best == "min" else max)(vals)
            lines.append(f"- meilleur {label} : `{n}` ({fmt(v)})")

    for r in results:
        lines += ["", f"## `{r['name']}`", "", "- dossier(s) : " + ", ".join(f"`{d}`" for d in r["dirs"]) + (" (repris depuis un checkpoint)" if len(r["dirs"]) > 1 else ""),
                  f"- dernier pas d'entraînement loggé : {fmt(r['last_train_step'])} / {r['cfg'].trainer.max_steps}",
                  f"- checkpoints : {', '.join(p.name for p in r['ckpts'][-6:]) or 'aucun'}"]
        if not r["steps"]:
            lines += ["", "Aucune validation enregistrée."]
            continue
        keys = [k for k, _, _ in present if any(k in r["val"][s] for s in r["steps"])]
        shown = r["steps"] if len(r["steps"]) <= 12 else [r["steps"][int(i * (len(r["steps"]) - 1) / 11)] for i in range(12)]
        lines += ["", "Évolution :", "", "| pas | " + " | ".join(dict((k, l) for k, l, _ in KEY_METRICS)[k] for k in keys) + " |",
                  "|---" * (len(keys) + 1) + "|"]
        for s in shown:
            lines.append(f"| {s} | " + " | ".join(fmt(r["val"][s].get(k)) for k in keys) + " |")
        lines += ["", "<details><summary>Toutes les métriques de validation finales</summary>", "", "| métrique | valeur |", "|---|---|"]
        lines += [f"| `{k}` | {fmt(v)} |" for k, v in sorted(r["last"].items())]
        lines += ["", "</details>"]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+", default=["runs"], help="dossiers où chercher les runs (save_dir du logger)")
    parser.add_argument("--runs", nargs="*", default=None, help="noms des runs (trainer.logger.name), dans l'ordre voulu")
    parser.add_argument("--prefix", default=None, help="tous les runs dont le nom commence par ce préfixe")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="Résultats des entraînements")
    args = parser.parse_args()

    found = find_runs(args.roots)
    names = args.runs if args.runs else sorted(n for n in found if args.prefix is None or n.startswith(args.prefix))
    missing = [n for n in names if n not in found]
    if missing:
        print("runs introuvables :", ", ".join(missing))
    results = [summarize(n, found[n]) for n in names if n in found]
    write_markdown(results, args.out, args.title)
    print(f"{len(results)} runs -> {args.out}")


if __name__ == "__main__":
    main()
