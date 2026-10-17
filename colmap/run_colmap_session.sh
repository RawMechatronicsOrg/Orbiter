#!/usr/bin/env bash
# run_colmap_session.sh
# =====================
# End-to-end COLMAP run for one Orbiter scan session.
#
# Reads:    /data/scans/<sid>/sfm_priors.json       (from the server)
#           /data/scans/<sid>/photos/               (materialized frames)
#           /data/scans/<sid>/masks/                (optional — see colmap/masks/)
# Writes:   /data/scans/<sid>/colmap/
#               sparse_priors/                       (cameras/images/rigs/frames + points3D)
#               database.db                          (COLMAP working DB)
#               sparse/0/                            (triangulated sparse, prior poses)
#               sparse_refined/arm/                  (rig mode: arm poses refined, frames held)
#               sparse_refined/final/                (poses refined, see POSE_REFINE)
#               rig_calibration.json                 (rig mode: arm pose per elevation ring)
#               dense/                               (undistorted + stereo workspace)
#               dense/fused.ply                      (final point cloud)
#
# Usage:    run_colmap_session.sh <sid> [--dry-run] [--gpu] [--sparse-only]
#
#   --dry-run      Print the planned command sequence and exit 0.
#   --gpu          Enable GPU feature extraction/matching and PatchMatch stereo
#                  (default: CPU features, CPU/GPU PatchMatch as COLMAP decides).
#   --sparse-only  Stop after pose refinement (steps 1-5): check the refined
#                  model before spending hours on the dense stage.

set -euo pipefail

SID="${1:-}"
shift || true

USE_GPU=0
DRY_RUN=0
SPARSE_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --gpu)         USE_GPU=1 ;;
        --dry-run)     DRY_RUN=1 ;;
        --sparse-only) SPARSE_ONLY=1 ;;
        *)
            echo "run_colmap_session.sh: unknown arg: $arg" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$SID" ]]; then
    cat >&2 <<'EOF'
usage: run_colmap_session.sh <session-id> [--dry-run] [--gpu] [--sparse-only]
  session-id    Subdirectory under /data/scans/ to operate on.
  --dry-run     Print planned commands and exit.
  --gpu         Use the GPU for feature extraction/matching (requires NVIDIA passthrough).
  --sparse-only Stop after pose refinement (no dense stage).
EOF
    exit 2
fi

SESSION_DIR="/data/scans/${SID}"
PRIORS_JSON="${SESSION_DIR}/sfm_priors.json"
COLMAP_DIR="${SESSION_DIR}/colmap"
PRIORS_SPARSE="${COLMAP_DIR}/sparse_priors"
DATABASE="${COLMAP_DIR}/database.db"
SPARSE_OUT="${COLMAP_DIR}/sparse/0"
REFINED_DIR="${COLMAP_DIR}/sparse_refined"
DENSE_DIR="${COLMAP_DIR}/dense"
FUSED_PLY="${DENSE_DIR}/fused.ply"

# COLMAP reads frames from photos/ (names in priors are basenames under that
# dir). `POST /scans/<sid>/sfm_priors` materializes it next to the manifest.
IMAGE_PATH="${SESSION_DIR}/photos"

# colmap/colmap:latest (3.13+) — FeatureExtraction/FeatureMatching, not Sift*.
COLMAP_GPU_INDEX="${ORBITER_COLMAP_GPU_INDEX:-0}"
COLMAP_MAX_IMAGE_SIZE="${ORBITER_COLMAP_MAX_IMAGE_SIZE:-3200}"
if (( USE_GPU == 1 )); then
    EXTRACT_GPU_FLAG="--FeatureExtraction.use_gpu=1 --FeatureExtraction.gpu_index=${COLMAP_GPU_INDEX} --FeatureExtraction.max_image_size=${COLMAP_MAX_IMAGE_SIZE}"
    MATCH_GPU_FLAG="--FeatureMatching.use_gpu=1 --FeatureMatching.gpu_index=${COLMAP_GPU_INDEX}"
else
    EXTRACT_GPU_FLAG="--FeatureExtraction.use_gpu=0"
    MATCH_GPU_FLAG="--FeatureMatching.use_gpu=0"
fi

# Longest side of the undistorted dense workspace. PatchMatch time grows with
# the pixel count, so full-size phone stills (4080 px) cost ~6x a 1600 px run.
# Unset keeps COLMAP's default: no cap.
DENSE_MAX_IMAGE_SIZE="${ORBITER_COLMAP_DENSE_MAX_IMAGE_SIZE:-}"
DENSE_SIZE_FLAG=""
if [[ -n "$DENSE_MAX_IMAGE_SIZE" ]]; then
    DENSE_SIZE_FLAG="--max_image_size ${DENSE_MAX_IMAGE_SIZE}"
fi

# Pose refinement before the dense stage. The rig's prior poses are off by
# millimetres, growing with elevation (2-3 mm at 0-22 deg, 13 mm / 1.9 deg at
# 75 deg on the 2026-10-17 bench), so triangulating with them frozen breaks
# tracks (mean length 2.7) and leaves a thick, blurred surface. "rounds"
# alternates bundle adjustment (poses, focal, distortion) with re-triangulating
# from scratch on the adjusted poses until a round adds under 3% mean track
# length (at most REFINE_MAX_ROUNDS); on that scan five rounds took the track
# length to 5.8 and the table plane from 4.4 to 2.4 mm RMS. It starts from
# the priors, so the model stays in the turntable frame. (pose_prior_mapper
# reached the same frame but needed ~2 h of CPU per scan; global_mapper
# ignores the priors and, with the static room in view, came out 258 mm off
# them.) "none" builds the dense cloud on the prior poses as before.
#
# "rig" models the turntable as a COLMAP rig (sfm_priors_to_colmap.py --rig):
# each elevation ring a sensor (ring 0 the reference), each photo a frame
# whose pose is the azimuth spin. It first refines the intrinsics on the
# single-camera model, then rebuilds the model as the rig with them. The arm
# rounds hold the frames and refine only the ring poses — one per ring, each
# supported by every photo on it — which is where the elevation error lives;
# rig_report.py writes the arm's measured pose per ring (rig_calibration.json).
# The frame rounds then hold the arm and free the frames for what is left per
# photo. The intrinsics stay fixed through both.
POSE_REFINE="${ORBITER_COLMAP_POSE_REFINE:-rounds}"
case "$POSE_REFINE" in
    rounds|rig|none) ;;
    *)
        echo "run_colmap_session.sh: ORBITER_COLMAP_POSE_REFINE must be rounds, rig or none, got: $POSE_REFINE" >&2
        exit 2
        ;;
esac
REFINE_MAX_ROUNDS=8
# Bundle-adjustment flags per refinement stage.
BA_FREE_FLAGS="--BundleAdjustment.refine_principal_point 0"
BA_ARM_FLAGS="--BundleAdjustment.refine_rig_from_world 0 --BundleAdjustment.refine_sensor_from_rig 1 \
--BundleAdjustment.refine_focal_length 0 --BundleAdjustment.refine_extra_params 0 \
--BundleAdjustment.refine_principal_point 0"
BA_FRAMES_FLAGS="--BundleAdjustment.refine_rig_from_world 1 --BundleAdjustment.refine_sensor_from_rig 0 \
--BundleAdjustment.refine_focal_length 0 --BundleAdjustment.refine_extra_params 0 \
--BundleAdjustment.refine_principal_point 0"
# The rig gives every ring its own camera, and COLMAP refines each on its own:
# focal length then trades against the arm's distance (on the joystick scan
# the rings' fy spread over 2726-3043 for one phone). So the rig stages hold
# the intrinsics, refined beforehand on the single-camera model in
# INTRINSICS_ROUNDS rounds.
INTRINSICS_ROUNDS=2
PRIORS_SPARSE_RIG="${COLMAP_DIR}/sparse_priors_rig"

# Memory caps (GB). COLMAP lets the PatchMatch map cache grow to 32 GB, which
# got a 361-view run at 2400 px OOM-killed on a 31 GB host; capping it changes
# speed, not results. Fusion loads every map at once (~30 GB for that scan);
# its cache is a separate knob because a cache much smaller than the maps
# thrashes: 8 GB for ~30 GB of maps sat on the first image for over 30 min.
# Unset keeps COLMAP's defaults (fusion: no cache).
CACHE_GB="${ORBITER_COLMAP_CACHE_GB:-}"
FUSION_CACHE_GB="${ORBITER_COLMAP_FUSION_CACHE_GB:-}"
PM_CACHE_FLAG=""
FUSION_CACHE_FLAG=""
if [[ -n "$CACHE_GB" ]]; then
    PM_CACHE_FLAG="--PatchMatchStereo.cache_size ${CACHE_GB}"
fi
if [[ -n "$FUSION_CACHE_GB" ]]; then
    FUSION_CACHE_FLAG="--StereoFusion.use_cache 1 --StereoFusion.cache_size ${FUSION_CACHE_GB}"
fi

# An interrupted run that already undistorted the refined model resumes at
# PatchMatch, which skips views whose maps exist. Delete colmap/dense to redo
# the sparse and refinement stages.
RESUME_DENSE=0
if [[ "$POSE_REFINE" != "none" && "$SPARSE_ONLY" == 0 && -f "$REFINED_DIR/final/images.bin" \
      && -f "$DENSE_DIR/stereo/patch-match.cfg" ]]; then
    RESUME_DENSE=1
fi

# Object masks (colmap/masks/generate_colmap_masks.py) — picked up
# automatically when the session has a non-empty masks/ dir. White = keep
# features, black = suppress (the static room).
MASKS_DIR="${SESSION_DIR}/masks"
MASK_FLAG=""
if [[ -d "$MASKS_DIR" ]] && [[ -n "$(ls -A "$MASKS_DIR" 2>/dev/null)" ]]; then
    MASK_FLAG="--ImageReader.mask_path=${MASKS_DIR}"
fi

# Camera-model flags derived from the priors intrinsics. Without them COLMAP
# defaults the database camera to SIMPLE_RADIAL while sparse_priors says
# PINHOLE/OPENCV — point_triangulator then aborts on the model mismatch.
CAMERA_MODEL_FLAGS=""
if [[ -f "$PRIORS_JSON" ]]; then
    CAMERA_MODEL_FLAGS="$(python3 /usr/local/bin/sfm_priors_to_colmap.py --emit-extractor-flags "$PRIORS_JSON")"
fi

# ---- Validation -----------------------------------------------------------

if (( DRY_RUN == 0 )); then
    if [[ ! -d "$SESSION_DIR" ]]; then
        echo "run_colmap_session.sh: session dir not found: $SESSION_DIR" >&2
        exit 1
    fi
    if [[ ! -f "$PRIORS_JSON" ]]; then
        echo "run_colmap_session.sh: sfm_priors.json missing — export it from the UI first." >&2
        echo "  expected at: $PRIORS_JSON" >&2
        exit 1
    fi
    if [[ ! -d "$IMAGE_PATH" ]]; then
        echo "run_colmap_session.sh: photos/ missing — POST /scans/${SID}/sfm_priors" >&2
        echo "  (the export also materializes the frames) or copy them in manually." >&2
        exit 1
    fi
fi

# ---- Helper: run-or-echo --------------------------------------------------
#
# Echoes a step header, then either runs the command or, in --dry-run
# mode, prints what would have run.

step() {
    local title="$1"; shift
    echo
    echo "=== ${title} ==="
    if (( DRY_RUN )); then
        printf '  +'
        printf ' %q' "$@"
        printf '\n'
        return 0
    fi
    # Profiling: emit start/end/duration markers around each step. The span
    # name is the colmap subcommand (or "priors" for the converter) so the
    # lines are trivially greppable across runs. The command runs as "$@";
    # capturing its rc via &&/|| keeps `set -e` from aborting before we
    # print the end marker, and `return $r` re-arms the abort at the call site.
    local name="$1"
    case "$1" in
        colmap)         name="$2" ;;
        python3|python) name="priors" ;;
    esac
    local s e r
    s=$(date +%s.%N)
    echo "[PROFILE] start name=${name} at=$(date -u +%FT%TZ)"
    "$@" && r=0 || r=$?
    e=$(date +%s.%N)
    echo "[PROFILE] end name=${name} rc=${r} dur=$(awk -v a="$s" -v b="$e" 'BEGIN{printf "%.3f", b-a}') at=$(date -u +%FT%TZ)"
    printf '  (%s took %ss)\n' "${name}" "$(awk -v a="$s" -v b="$e" 'BEGIN{printf "%.1f", b-a}')"
    return "$r"
}

# ---- Helpers: pose refinement ---------------------------------------------
#
# refine_rounds <label> <input model> <max rounds> <bundle_adjuster flags...>
# Alternates bundle adjustment with a from-scratch re-triangulation on the
# adjusted poses until a round adds under 3% mean track length. Leaves the
# last triangulated model in REFINED_MODEL.
refine_rounds() {
    local label="$1" model="$2" max_rounds="$3"
    shift 3
    local prev_track=0 track round
    for (( round = 1; round <= max_rounds; round++ )); do
        (( DRY_RUN )) || mkdir -p "$REFINED_DIR/${label}_ba$round" "$REFINED_DIR/${label}_tri$round"
        step "5/8 ${label} round $round: bundle_adjuster" \
            colmap bundle_adjuster \
                --input_path  "$model" \
                --output_path "$REFINED_DIR/${label}_ba$round" \
                "$@"
        step "5/8 ${label} round $round: point_triangulator (from scratch)" \
            colmap point_triangulator \
                --database_path "$DATABASE" \
                --image_path    "$IMAGE_PATH" \
                --input_path    "$REFINED_DIR/${label}_ba$round" \
                --output_path   "$REFINED_DIR/${label}_tri$round" \
                --clear_points  1
        model="$REFINED_DIR/${label}_tri$round"
        (( DRY_RUN )) && break
        track="$(colmap model_analyzer --path "$model" 2>&1 | awk '/Mean track length/ {print $NF}')"
        echo "  ${label} round ${round}: mean track length ${track}"
        if awk -v a="$prev_track" -v b="$track" 'BEGIN { exit !(a > 0 && b < a * 1.03) }'; then
            break
        fi
        prev_track="$track"
    done
    REFINED_MODEL="$model"
}

# final_adjustment <input model> <output dir> <what> <bundle_adjuster flags...>
final_adjustment() {
    local input="$1" output="$2" what="$3"
    shift 3
    (( DRY_RUN )) || mkdir -p "$output"
    step "5/8 final bundle_adjuster: ${what} -> ${output#"$COLMAP_DIR"/}" \
        colmap bundle_adjuster --input_path "$input" --output_path "$output" "$@"
}

# ---- Pipeline plan --------------------------------------------------------

echo "Orbiter COLMAP runner"
echo "  session id : ${SID}"
echo "  session dir: ${SESSION_DIR}"
echo "  use GPU    : $([[ $USE_GPU == 1 ]] && echo yes || echo no)"
echo "  masks      : $([[ -n $MASK_FLAG ]] && echo "$MASKS_DIR" || echo none)"
echo "  dense size : ${DENSE_MAX_IMAGE_SIZE:-full}"
echo "  pose refine: ${POSE_REFINE}"
echo "  cache (GB) : patch match ${CACHE_GB:-colmap default}, fusion ${FUSION_CACHE_GB:-none}"
echo "  resume     : $([[ $RESUME_DENSE == 1 ]] && echo "yes, at patch_match_stereo" || echo no)"
echo "  dry run    : $([[ $DRY_RUN == 1 ]] && echo yes || echo no)"

if (( DRY_RUN == 0 )); then
    mkdir -p "$PRIORS_SPARSE" "$SPARSE_OUT" "$DENSE_DIR"
fi

# Wall-clock start for the end-of-run total (per-step times come from step()).
SCRIPT_START=$(date +%s.%N)

step "1/8 feature_extractor (gpu=$USE_GPU)" \
    colmap feature_extractor \
        --database_path "$DATABASE" \
        --image_path    "$IMAGE_PATH" \
        --ImageReader.single_camera=1 \
        $CAMERA_MODEL_FLAGS \
        $MASK_FLAG \
        $EXTRACT_GPU_FLAG

step "2/8 exhaustive_matcher (gpu=$USE_GPU)" \
    colmap exhaustive_matcher \
        --database_path "$DATABASE" \
        $MATCH_GPU_FLAG

step "3/8 convert sfm_priors.json -> COLMAP text model (sync to database)" \
    python3 /usr/local/bin/sfm_priors_to_colmap.py "$PRIORS_JSON" "$PRIORS_SPARSE" \
        --database "$DATABASE"

if (( RESUME_DENSE )); then
    echo
    echo "=== 4-6/8 skipped: dense/ already undistorted from sparse_refined/final, resuming ==="
else
    step "4/8 point_triangulator (priors -> sparse/0)" \
        colmap point_triangulator \
            --database_path "$DATABASE" \
            --image_path    "$IMAGE_PATH" \
            --input_path    "$PRIORS_SPARSE" \
            --output_path   "$SPARSE_OUT"

    # The model the dense stage starts from: the refined one when refinement is on.
    DENSE_INPUT="$SPARSE_OUT"
    if [[ "$POSE_REFINE" == "none" ]]; then
        echo
        echo "=== 5/8 pose refinement: off (dense on prior poses) ==="
    else
        if (( DRY_RUN == 0 )); then
            rm -rf "$REFINED_DIR"
        fi
        if [[ "$POSE_REFINE" == "rig" ]]; then
            refine_rounds intrinsics "$SPARSE_OUT" "$INTRINSICS_ROUNDS" $BA_FREE_FLAGS
            final_adjustment "$REFINED_MODEL" "$REFINED_DIR/intrinsics" "one camera, for the intrinsics" $BA_FREE_FLAGS
            if (( DRY_RUN == 0 )); then
                mkdir -p "$REFINED_DIR/intrinsics_txt" "$REFINED_DIR/rig_priors"
                colmap model_converter --input_path "$REFINED_DIR/intrinsics" \
                    --output_path "$REFINED_DIR/intrinsics_txt" --output_type TXT
            fi
            step "5/8 turntable rig: priors + refined intrinsics -> sparse_priors_rig" \
                python3 /usr/local/bin/sfm_priors_to_colmap.py "$PRIORS_JSON" "$PRIORS_SPARSE_RIG" \
                    --database "$DATABASE" --rig --intrinsics-from "$REFINED_DIR/intrinsics_txt"
            step "5/8 point_triangulator (rig priors -> sparse_refined/rig_priors)" \
                colmap point_triangulator \
                    --database_path "$DATABASE" \
                    --image_path    "$IMAGE_PATH" \
                    --input_path    "$PRIORS_SPARSE_RIG" \
                    --output_path   "$REFINED_DIR/rig_priors"
            refine_rounds arm "$REFINED_DIR/rig_priors" "$REFINE_MAX_ROUNDS" $BA_ARM_FLAGS
            final_adjustment "$REFINED_MODEL" "$REFINED_DIR/arm" "arm (frames held)" $BA_ARM_FLAGS
            if (( DRY_RUN == 0 )); then
                mkdir -p "$REFINED_DIR/arm_txt"
                colmap model_converter --input_path "$REFINED_DIR/arm" \
                    --output_path "$REFINED_DIR/arm_txt" --output_type TXT
            fi
            step "5/8 arm pose per ring -> rig_calibration.json" \
                python3 /usr/local/bin/rig_report.py "$PRIORS_JSON" \
                    "$REFINED_DIR/arm_txt" "$COLMAP_DIR/rig_calibration.json"
            refine_rounds frames "$REFINED_DIR/arm" 3 $BA_FRAMES_FLAGS
            final_adjustment "$REFINED_MODEL" "$REFINED_DIR/final" "frames (arm and intrinsics held)" $BA_FRAMES_FLAGS
        else
            refine_rounds free "$SPARSE_OUT" "$REFINE_MAX_ROUNDS" $BA_FREE_FLAGS
            final_adjustment "$REFINED_MODEL" "$REFINED_DIR/final" "all poses" $BA_FREE_FLAGS
        fi
        DENSE_INPUT="$REFINED_DIR/final"
        if (( DRY_RUN == 0 )); then
            rm -rf "$REFINED_DIR"/*_ba* "$REFINED_DIR"/*_tri*
            colmap model_analyzer --path "$DENSE_INPUT" 2>&1 | grep -E "Images:|Points:|Mean track|reprojection" || true
        fi
    fi

    if (( SPARSE_ONLY )); then
        echo
        echo "sparse only: refined model in ${DENSE_INPUT}, dense stage skipped"
        echo "total: $(awk -v a="$SCRIPT_START" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')s"
        exit 0
    fi

    step "6/8 image_undistorter ($(basename "$(dirname "$DENSE_INPUT")")/$(basename "$DENSE_INPUT") -> dense/)" \
        colmap image_undistorter \
            --image_path    "$IMAGE_PATH" \
            --input_path    "$DENSE_INPUT" \
            --output_path   "$DENSE_DIR" \
            --output_type   COLMAP \
            $DENSE_SIZE_FLAG
fi

step "7/8 patch_match_stereo" \
    colmap patch_match_stereo \
        --workspace_path        "$DENSE_DIR" \
        --workspace_format      COLMAP \
        --PatchMatchStereo.geom_consistency true \
        $PM_CACHE_FLAG

step "8/8 stereo_fusion -> fused.ply" \
    colmap stereo_fusion \
        --workspace_path        "$DENSE_DIR" \
        --workspace_format      COLMAP \
        --input_type            geometric \
        --output_path           "$FUSED_PLY" \
        $FUSION_CACHE_FLAG

if (( DRY_RUN )); then
    echo
    echo "(dry-run) would write: $FUSED_PLY"
else
    echo
    echo "done. fused point cloud: $FUSED_PLY"
    echo "total: $(awk -v a="$SCRIPT_START" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')s"
fi
