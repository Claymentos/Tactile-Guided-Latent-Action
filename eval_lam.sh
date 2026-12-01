#!/bin/bash
#SBATCH --job-name=eval_lam
#SBATCH --output=logs/eval_lam.%A_%a.out
#SBATCH --error=logs/eval_lam.%A_%a.err

#SBATCH -A uli@h100
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -t 2:00:00
#SBATCH --qos=qos_gpu_h100-dev

# Évaluation (eval_lam.py) de runs LAM / TactileLAM sur le split val d'EgoTouch.
#
# Chaque argument est soit le nom wandb du run (trainer.logger.name, ex. lam_egotouch), soit un dossier
# runs/wandb/offline-run-... . Pour un nom, le run le plus récent de ce nom qui a un last.ckpt est pris.
# Les résultats vont dans eval/<nom du run>/ (summary.json, code_dictionary.csv, figures).
#
#   un job par run (en parallèle, recommandé) :
#     sbatch --array=0-2 eval_lam.sh lam_egotouch lam_egotouch_patches_loss_0_03 lam_egotouch_patches_loss_no_spatial_embedding
#   tous les runs à la suite dans un seul job :
#     sbatch eval_lam.sh lam_egotouch lam_egotouch_patches_loss_0_03
#   options d'eval_lam.py communes à tous les runs (test rapide, autre split, autre checkpoint...) :
#     EVAL_ARGS="--max-batches 20" sbatch eval_lam.sh lam_egotouch
#     CKPT=epoch=66-step=15000.ckpt sbatch eval_lam.sh lam_egotouch

REPO=/lustre/fswork/projects/rech/iyg/uvx44rt/Tactile-Guided-Latent-Action
CKPT=${CKPT:-last.ckpt}

module purge
module load arch/h100
module load pytorch-gpu/py3/2.8.0

export PYTHONUSERBASE=$WORK/.local_lam_pt2.8
export PYTHONPATH=$REPO:$PYTHONPATH
cd $REPO
mkdir -p eval

run_name() {        # nom wandb du run, lu dans le model_config.yaml sauvegardé par train.py
    grep -A6 'WandbLogger' "$1/model_config.yaml" | sed -n 's/^ *name: *//p' | head -1
}

find_ckpt_dir() {   # dossier checkpoints/ d'un run, à partir de son nom ou de son dossier
    local arg=${1%/}
    if [ -d "$arg" ]; then
        [ -d "$arg/checkpoints" ] && arg=$arg/checkpoints
        echo "$arg"
        return
    fi
    for dir in $(ls -td runs/wandb/offline-run-*/checkpoints 2>/dev/null); do
        if [ -f "$dir/$CKPT" ] && [ "$(run_name "$dir")" = "$arg" ]; then
            echo "$dir"
            return
        fi
    done
}

runs=("$@")
[ -n "$SLURM_ARRAY_TASK_ID" ] && runs=("${runs[$SLURM_ARRAY_TASK_ID]}")
[ ${#runs[@]} -eq 0 ] && { echo "usage : sbatch eval_lam.sh <nom du run ou dossier> ..."; exit 1; }

status=0
for run in "${runs[@]}"; do
    ckpt_dir=$(find_ckpt_dir "$run")
    if [ -z "$ckpt_dir" ] || [ ! -f "$ckpt_dir/$CKPT" ]; then
        echo "!!! $run : aucun $CKPT trouvé" >&2
        status=1
        continue
    fi
    name=$(run_name "$ckpt_dir")
    name=${name:-$(basename "$(dirname "$ckpt_dir")")}
    echo "=== $name : $ckpt_dir/$CKPT -> eval/$name"
    srun python eval_lam.py --checkpoint "$ckpt_dir/$CKPT" --num-workers 20 --out "eval/$name" $EVAL_ARGS || status=1
done
exit $status
