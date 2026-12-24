#!/usr/bin/env bash
# bash scripts/run_phycove_cf.sh auto|rescore
# One WORK per prediction set. The official trackers reuse tracks by case name.
# PRED_ROOT and PRED_ROOT_REAL contain minimax_h3/videos/<scene>/<case>.mp4.
set -euo pipefail

if [[ $# != 1 || ( $1 != auto && $1 != rescore ) ]]; then
    echo "Usage: bash scripts/run_phycove_cf.sh auto|rescore" >&2
    exit 2
fi
mode=$1
: "${PHYCOVE_ROOT:?}" "${PHYCOVE_REPO:?}" "${PRED_ROOT:?}" "${PRED_ROOT_REAL:?}" "${WORK:?}"
python_bin=${CF_PYTHON:-python3}
export NPROC=${NPROC:-8} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
unset ONLY ONLYS EXTRA_MODELS DUMPREF DUMPTRACK DUMPTRACK_REFS DUMPTRACK_DIR SHAPEDIR
if [[ $mode == auto ]]; then
    : "${SAM2_CKPT:?Set SAM2_CKPT to sam2_hiera_large.pt}" "${COTRACKER_CKPT:?Set COTRACKER_CKPT to scaled_offline.pth}"
    export SAM2_CFG=${SAM2_CFG:-sam2_hiera_l.yaml}
    IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0}"
    for checkpoint in "$SAM2_CKPT" "$COTRACKER_CKPT"; do
        [[ -r $checkpoint ]] || { echo "Cannot read checkpoint $checkpoint" >&2; exit 2; }
    done
    echo "Automatic CF includes no human verification. Review cf_sim_todo_main.json and real track failures before reporting verified scores." >&2
fi

logs="$WORK/logs"
cf="$WORK/metrics/cf"
mkdir -p "$logs"
# Keep compatibility changes in WORK. The released scripts enumerate eight
# models, including empty baselines, and some use fixed-size CPU pools.
"$python_bin" - "$PHYCOVE_REPO/eval/metrics" "$WORK" "$mode" <<'PY'
import json
import os
import re
import shutil
import sys
from pathlib import Path

src, work = map(Path, sys.argv[1:3])
import cv2
import numpy
if sys.argv[3] == "auto":
    # A missing SAM 2 installation would otherwise surface after all CoTracker jobs.
    sys.path.insert(0, os.environ.get("COTRACKER_REPO", "co-tracker"))
    import torch
    from cotracker.predictor import CoTrackerPredictor
    from sam2.build_sam import build_sam2_video_predictor
    count = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    if torch.cuda.device_count() != count:
        raise SystemExit("CF_PYTHON cannot access all GPUs selected by --devices")
    shard_file = work / "tracking_shards.txt"
    if shard_file.exists() and int(shard_file.read_text()) != count:
        raise SystemExit("Resume with the original number of GPUs or use a new --cf-work")
    shard_file.write_text(str(count))
for cfg in (src / "cf/configs").glob("*.json"):
    if not (work / cfg.name).exists():
        shutil.copyfile(cfg, work / cfg.name)
roots = {"sim": Path(os.environ["PRED_ROOT"]), "real": Path(os.environ["PRED_ROOT_REAL"])}
cases = json.loads((work / "edit_types.json").read_text())
if len(cases) != 533:
    raise SystemExit("Expected the full 533-case PhyCoVE release")
for case in cases:
    video = roots[case["split"]] / "minimax_h3/videos" / case["scene"] / (case["case"] + ".mp4")
    if not video.is_file():
        raise SystemExit(f"Missing CF prediction {video}")

for folder in ("common", "cf/tracking", "cf/scoring"):
    dest = work / "metrics" / folder
    dest.mkdir(parents=True, exist_ok=True)
    for script in (src / folder).glob("*.py"):
        text = script.read_text()
        text = re.sub(r"^MODELS = \[.*$", 'MODELS = ["minimax_h3"]', text, flags=re.M)
        text = re.sub(r"^SHORT = \[.*$", 'SHORT = ["MiniMax"]', text, flags=re.M)
        text = re.sub(r"with Pool\((16|32)\)", 'with Pool(int(os.environ["NPROC"]))', text)
        if script.stem == "cam_stats":
            # Every first-frame ECC fit may have failed. Skip that summary only.
            text = text.replace("np.percentile(mi, 90)", "(np.percentile(mi, 90) if len(mi) else np.nan)")
        if script.stem in ("cam_retrack", "cam_retrack2"):
            # A skipped NPZ would otherwise erase its alignment log on restart.
            # Repeat an interrupted camera shard until its JSON has been written.
            text = text.replace("    if out.exists():\n        continue\n", "")
        text = text.replace("cam_retrack_[0-9].json", "cam_retrack_[0-9]*.json")
        (dest / script.name).write_text(text)
PY

run_cpu() {
    local script=$1
    shift
    echo "[CF] $script $*"
    "$python_bin" -u "$cf/$script.py" "$WORK" "$@"
}

run_shards() {
    local script=$1 label=$2
    shift 2
    local count=${#devices[@]} index failed=0
    local -a pids=() args
    echo "[CF] $label on $count GPU(s), logs in $logs"
    for index in "${!devices[@]}"; do
        if [[ $script == cam_retrack* && -s "$WORK/${script}_${index}.json" &&
              -f "$logs/${label}_${index}_of_${count}.done" ]]; then
            continue
        fi
        args=("$index" "$count" "$@")
        if [[ $script == reseed ]]; then
            args=(cf_sim_detail_pass1.json "$index" "$count")
        fi
        # reseed2 consumes the JSON lines on reseed's stdout, including the
        # cases already completed before an interrupted run. Keep stderr separate.
        CUDA_VISIBLE_DEVICES="${devices[index]}" "$python_bin" -u "$cf/tracking/$script.py" \
            "$WORK" "${args[@]}" >>"$logs/${label}_$index.log" 2>>"$logs/${label}_$index.err" &
        pids[index]=$!
    done
    for index in "${!pids[@]}"; do
        if ! wait "${pids[index]}"; then
            echo "[CF] $label shard $index failed. See $logs/${label}_$index.err" >&2
            failed=1
        elif [[ $script == cam_retrack* ]]; then
            touch "$logs/${label}_${index}_of_${count}.done"
        fi
    done
    return "$failed"
}

run_sam2() {
    local jobs=$1 directory=$2
    OUTDIR="$directory" KEYS="${3:-cas}" run_shards track_sam2 "${directory}_${jobs}" "$jobs.json"
}

if [[ $mode == auto ]]; then
    run_cpu tracking/seed_objects
    for stage in track_seeds track_refs_mild grid_tracks; do
        run_shards "$stage" "$stage"
    done
    run_cpu tracking/cam_stats
    run_shards cam_retrack cam_retrack
    run_shards cam_retrack2 cam_retrack2
    run_cpu tracking/build_sam2_jobs
    run_cpu tracking/build_sam2_refs
    run_cpu tracking/build_sam2_extra cam
    jobs=(sam2_jobs sam2_jobs_ref sam2_jobs_cam)
    if [[ -f $WORK/manual_prompts.json ]]; then
        run_cpu tracking/build_sam2_extra man
        jobs+=(sam2_jobs_man)
    fi
    for job in "${jobs[@]}"; do
        run_sam2 "$job" sam2_tracks ca
        run_sam2 "$job" sam2_shape
    done
    for stage in validate_trackers cut_detect timed_prep added_prep; do
        run_cpu "tracking/$stage"
    done
    run_cpu tracking/liquid_regions liquid_cases.json
    run_cpu tracking/refman jobs
    run_sam2 sam2_jobs_refman sam2_refman
    run_cpu tracking/refman validate
    DUMPTRACK=1 run_cpu scoring/cf_sim _pass1
    run_shards reseed reseed
    run_shards reseed2 reseed2 "$logs"/reseed_[0-9]*.log
    run_cpu tracking/ref_check
    run_cpu tracking/refman2 jobs
    run_sam2 sam2_jobs_refman2 sam2_refman2
    run_cpu tracking/refman2 validate

    run_cpu tracking/real_blobs
    run_cpu tracking/real_jobs ref
    run_sam2 sam2_jobs_realref sam2_real
    run_cpu tracking/real_jobs pred
    run_sam2 sam2_jobs_realpred sam2_realpred
else
    echo "[CF] Reusing tracks and review records in $WORK. New SAM 2 prompts must already have been tracked." >&2
    for directory in seed_tracks seed_tracks_mild sam2_tracks sam2_shape liquid_tracks sam2_real sam2_realpred; do
        compgen -G "$WORK/$directory/*.npz" >/dev/null || {
            echo "No tracks in $WORK/$directory. Run auto first." >&2
            exit 2
        }
    done
fi

# The release omits prediction-specific human prompts and candidate picks.
# Use them when supplied, and do not fabricate any missing manual decisions.
if [[ -f $WORK/real_pred_picks.json ]]; then
    [[ -f $WORK/realcand_list.json ]] || { echo "Missing $WORK/realcand_list.json" >&2; exit 2; }
    run_cpu tracking/real_pick
fi
DUMPTRACK=1 run_cpu scoring/cf_sim _main
later_cases=$("$python_bin" -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))))' "$WORK/later_frames.json")
ONLY="$later_cases" DUMPREF=1 DUMPTRACK=1 DUMPTRACK_REFS=1 DUMPTRACK_DIR=tracks_pre \
    run_cpu scoring/cf_sim _later
run_cpu scoring/cf_later_frames _main _final _later
run_cpu scoring/cf_real _final
echo "[CF] $WORK/cf_sim_final.json and $WORK/cf_real_final.json"
