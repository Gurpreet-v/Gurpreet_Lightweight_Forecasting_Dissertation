#!/bin/bash

set -uo pipefail
MIN_MEM=5000
RESERVED_MEM=3000
CHECK_INTERVAL=120
MAX_RETRIES=2
EPOCHS=300
DATA_DIR="../../data"

KEYS=("pm1" "pm2p5" "pm10")
LEADTIMES=(6 12 18 24 36 48)
SKIP_BASELINES=false
SKIP_TRAIN=false
SKIP_TEST=false
SKIP_PLOTS=false
PARALLEL=false
LOSS_ARGS=""
RUN_ABLATIONS=false
ABLATION_KEY="pm2p5"
ABLATION_EPOCHS=150
ABLATION_SELECT=""


while [[ $# -gt 0 ]]; do
    case $1 in
        --keys)            IFS=',' read -ra KEYS <<< "$2"; shift 2 ;;
        --leadtimes)       IFS=',' read -ra LEADTIMES <<< "$2"; shift 2 ;;
        --skip-baselines)  SKIP_BASELINES=true; shift ;;
        --train-only)      SKIP_BASELINES=true; SKIP_TEST=true; SKIP_PLOTS=true; shift ;;
        --test-only)       SKIP_BASELINES=true; SKIP_TRAIN=true; SKIP_PLOTS=true; shift ;;
        --skip-plots)      SKIP_PLOTS=true; shift ;;
        --parallel)        PARALLEL=true; shift ;;
        --epochs)          EPOCHS=$2; shift 2 ;;
        --data-dir)        DATA_DIR=$2; shift 2 ;;
        --use-ms-ssim)     LOSS_ARGS="$LOSS_ARGS --use-ms-ssim"; shift ;;
        --use-spectral)    LOSS_ARGS="$LOSS_ARGS --use-spectral"; shift ;;
        --use-gradient)    LOSS_ARGS="$LOSS_ARGS --use-gradient"; shift ;;
        --use-charbonnier) LOSS_ARGS="$LOSS_ARGS --use-charbonnier"; shift ;;
        --use-learnable-weights) LOSS_ARGS="$LOSS_ARGS --use-learnable-weights"; shift ;;
        --w-spec)          LOSS_ARGS="$LOSS_ARGS --w-spec $2"; shift 2 ;;
        --w-grad)          LOSS_ARGS="$LOSS_ARGS --w-grad $2"; shift 2 ;;
        --ablations)       RUN_ABLATIONS=true; SKIP_BASELINES=true; shift ;;
        --ablation-key)    ABLATION_KEY=$2; shift 2 ;;
        --ablation-select) ABLATION_SELECT=$2; shift 2 ;;
        --ablation-epochs) ABLATION_EPOCHS=$2; shift 2 ;;
        *)                 echo "Unknown arg: $1"; exit 1 ;;
    esac
done

PYTHON=$(which python)
echo ""
echo "═══════════════════════════════════════════════════"
echo "  pm48 U-Net GPU Scheduler"
echo "═══════════════════════════════════════════════════"
echo "  Keys:       ${KEYS[*]}"
echo "  Lead times: ${LEADTIMES[*]}"
echo "  Epochs:     $EPOCHS"
echo "  Loss args:  ${LOSS_ARGS:-"(default)"}"
echo "  Ablations:  $RUN_ABLATIONS"
echo "  Mode:       $([ "$PARALLEL" = true ] && echo "PARALLEL" || echo "SERIAL")"
echo "═══════════════════════════════════════════════════"



get_gpu_slots() {
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | \
    while IFS=',' read -r GPU MEM; do
        GPU=$(echo "$GPU" | xargs); MEM=$(echo "$MEM" | xargs)
        AVAILABLE=$((MEM - RESERVED_MEM))
        SLOTS=$((AVAILABLE / MIN_MEM))
        for ((i=0; i<SLOTS; i++)); do echo "$GPU"; done
    done
}



process_queue() {
    local PHASE=$1; local -n QUEUE=$2; local -n DONE=$3; local TOTAL=$4; local RUN_FN=$5
    while [ ${#QUEUE[@]} -gt 0 ]; do
        mapfile -t GPUS < <(get_gpu_slots)
        if [ ${#GPUS[@]} -eq 0 ]; then
            echo "  No GPU slots. Waiting ${CHECK_INTERVAL}s..."; sleep $CHECK_INTERVAL; continue
        fi
        if [ "$PARALLEL" = true ]; then
            PIDS=(); INFOS=()
            for GPU in "${GPUS[@]}"; do
                [ ${#QUEUE[@]} -eq 0 ] && break
                JOB=${QUEUE[0]}; QUEUE=("${QUEUE[@]:1}")
                IFS=',' read -r K L R <<< "$JOB"
                $RUN_FN "$GPU" "$K" "$L" "$R" &
                PIDS+=($!); INFOS+=("$K,$L,$R")
            done
            for i in "${!PIDS[@]}"; do
                wait "${PIDS[$i]}"; EC=$?
                IFS=',' read -r K L R <<< "${INFOS[$i]}"
                if [ $EC -eq 0 ]; then DONE=$((DONE+1)); echo "  ✓ $PHASE $K@${L}h ($DONE/$TOTAL)"
                elif [ "$R" -lt "$MAX_RETRIES" ]; then QUEUE+=("$K,$L,$((R+1))")
                else echo "  ✗ $PHASE $K@${L}h FAILED"; fi
            done
            [ ${#QUEUE[@]} -gt 0 ] && sleep $CHECK_INTERVAL
        else
            GPU=${GPUS[0]}; JOB=${QUEUE[0]}; QUEUE=("${QUEUE[@]:1}")
            IFS=',' read -r K L R <<< "$JOB"
            $RUN_FN "$GPU" "$K" "$L" "$R"; EC=$?
            if [ $EC -eq 0 ]; then DONE=$((DONE+1)); echo "  ✓ $PHASE $K@${L}h ($DONE/$TOTAL)"
            elif [ "$R" -lt "$MAX_RETRIES" ]; then QUEUE+=("$K,$L,$((R+1))")
            else echo "  ✗ $PHASE $K@${L}h FAILED"; fi
        fi
    done
}



process_abl_queue() {
    local PHASE=$1; local -n QUEUE=$2; local -n DONE=$3; local TOTAL=$4; local RUN_FN=$5
    while [ ${#QUEUE[@]} -gt 0 ]; do
        mapfile -t GPUS < <(get_gpu_slots)
        if [ ${#GPUS[@]} -eq 0 ]; then
            echo "  No GPU slots. Waiting ${CHECK_INTERVAL}s..."; sleep $CHECK_INTERVAL; continue
        fi
        if [ "$PARALLEL" = true ]; then
            PIDS=(); INFOS=()
            for GPU in "${GPUS[@]}"; do
                [ ${#QUEUE[@]} -eq 0 ] && break
                JOB="${QUEUE[0]}"; QUEUE=("${QUEUE[@]:1}")
                IFS='|' read -r NAME EXTRA RETRY <<< "$JOB"
                $RUN_FN "$GPU" "$NAME" "$EXTRA" "$RETRY" &
                PIDS+=($!); INFOS+=("$NAME|$EXTRA|$RETRY")
            done
            for i in "${!PIDS[@]}"; do
                wait "${PIDS[$i]}"; EC=$?
                IFS='|' read -r NAME EXTRA RETRY <<< "${INFOS[$i]}"
                if [ $EC -eq 0 ]; then DONE=$((DONE+1)); echo "  ✓ $PHASE $NAME ($DONE/$TOTAL)"
                elif [ "$RETRY" -lt "$MAX_RETRIES" ]; then QUEUE+=("$NAME|$EXTRA|$((RETRY+1))")
                else echo "  ✗ $PHASE $NAME FAILED"; fi
            done
            [ ${#QUEUE[@]} -gt 0 ] && sleep $CHECK_INTERVAL
        else
            GPU=${GPUS[0]}; JOB="${QUEUE[0]}"; QUEUE=("${QUEUE[@]:1}")
            IFS='|' read -r NAME EXTRA RETRY <<< "$JOB"
            $RUN_FN "$GPU" "$NAME" "$EXTRA" "$RETRY"; EC=$?
            if [ $EC -eq 0 ]; then DONE=$((DONE+1)); echo "  ✓ $PHASE $NAME ($DONE/$TOTAL)"
            elif [ "$RETRY" -lt "$MAX_RETRIES" ]; then QUEUE+=("$NAME|$EXTRA|$((RETRY+1))")
            else echo "  ✗ $PHASE $NAME FAILED"; fi
        fi
    done
}



if [ "$RUN_ABLATIONS" = false ]; then


if [ "$SKIP_BASELINES" = false ]; then
    echo ""; echo "  Step 0: Baselines"
    for key in "${KEYS[@]}"; do
        $PYTHON -m scripts.compute_baselines --key "$key" --data-dir "$DATA_DIR"
    done
fi


declare -a TRQ=(); declare -a TEQ=()
for key in "${KEYS[@]}"; do for lt in "${LEADTIMES[@]}"; do
    [ "$SKIP_TRAIN" = false ] && TRQ+=("${key},${lt},1")
    [ "$SKIP_TEST" = false ] && TEQ+=("${key},${lt},1")
done; done
TTR=${#TRQ[@]}; TTE=${#TEQ[@]}; DTR=0; DTE=0


run_train() {
    CUDA_VISIBLE_DEVICES=$1 $PYTHON -m scripts.train --key "$2" --leadtime "$3" \
        --epochs "$EPOCHS" --data-dir "$DATA_DIR" $LOSS_ARGS; return $?
}
run_test() {
    CUDA_VISIBLE_DEVICES=$1 $PYTHON -m scripts.test --key "$2" --leadtime "$3" \
        --data-dir "$DATA_DIR" $LOSS_ARGS; return $?
}


if [ "$SKIP_TRAIN" = false ] && [ $TTR -gt 0 ]; then
    echo ""; echo "  Step 1: Training ($TTR jobs)"
    process_queue "TRAIN" TRQ DTR $TTR run_train
fi


if [ "$SKIP_TEST" = false ] && [ $TTE -gt 0 ]; then
    echo ""; echo "  Step 2: Testing ($TTE jobs)"
    process_queue "TEST" TEQ DTE $TTE run_test
fi


if [ "$SKIP_PLOTS" = false ]; then
    echo ""; echo "  Step 3: Plots"
    for key in "${KEYS[@]}"; do
        $PYTHON -m scripts.plot_results --key "$key" 2>/dev/null || echo "  (plots skipped for $key)"
    done
fi

echo ""; echo "  DONE  Train: $DTR/$TTR  Test: $DTE/$TTE"

fi  



if [ "$RUN_ABLATIONS" = true ]; then

echo ""; echo "═══ ABLATION MODE ═══"
echo "  Key=$ABLATION_KEY  Epochs=$ABLATION_EPOCHS  Select=${ABLATION_SELECT:-all}"

ABL_CKPT="./checkpoints/ablations"
ABL_RES="./results/ablations"
mkdir -p "$ABL_CKPT" "$ABL_RES"

ALL_ABL=(
    "E1_t1|--leadtime 48 --input-timesteps 1 --tag ablE1_t1|--leadtime 48 --input-timesteps 1 --tag ablE1_t1"
    "E1_t2|--leadtime 48 --input-timesteps 2 --tag ablE1_t2|--leadtime 48 --input-timesteps 2 --tag ablE1_t2"
    "E1_t4|--leadtime 48 --input-timesteps 4 --tag ablE1_t4|--leadtime 48 --input-timesteps 4 --tag ablE1_t4"
    "E2_res48|--leadtime 48 --residual 1 --tag ablE2_res48|--leadtime 48 --residual 1 --tag ablE2_res48"
    "E2_dir24|--leadtime 24 --residual 0 --tag ablE2_dir24|--leadtime 24 --residual 0 --tag ablE2_dir24"
    "E3_small|--leadtime 48 --features 16,32,64,128,256 --tag ablE3_small|--leadtime 48 --features 16,32,64,128,256 --tag ablE3_small"
    "E4_film|--leadtime 48 --use-film --tag ablE4_film|--leadtime 48 --use-film --tag ablE4_film"
    "E5_random|--leadtime 48 --split random --tag ablE5_random|--leadtime 48 --split random --tag ablE5_random"
    "E6_msssim|--leadtime 48 --use-ms-ssim --tag ablE6_msssim|--leadtime 48 --use-ms-ssim --tag ablE6_msssim"
    "E6_spec|--leadtime 48 --use-spectral --tag ablE6_spec|--leadtime 48 --use-spectral --tag ablE6_spec"
    "E6_grad|--leadtime 48 --use-gradient --tag ablE6_grad|--leadtime 48 --use-gradient --tag ablE6_grad"
    "E6_msssim_spec|--leadtime 48 --use-ms-ssim --use-spectral --tag ablE6_msssim_spec|--leadtime 48 --use-ms-ssim --use-spectral --tag ablE6_msssim_spec"
    "E6_msssim_grad|--leadtime 48 --use-ms-ssim --use-gradient --tag ablE6_msssim_grad|--leadtime 48 --use-ms-ssim --use-gradient --tag ablE6_msssim_grad"
    "E6_spec_grad|--leadtime 48 --use-spectral --use-gradient --tag ablE6_spec_grad|--leadtime 48 --use-spectral --use-gradient --tag ablE6_spec_grad"
    "E6_all3|--leadtime 48 --use-ms-ssim --use-spectral --use-gradient --tag ablE6_all3|--leadtime 48 --use-ms-ssim --use-spectral --use-gradient --tag ablE6_all3"
    "E6_charb_all|--leadtime 48 --use-charbonnier --use-ms-ssim --use-spectral --use-gradient --tag ablE6_charb_all|--leadtime 48 --use-charbonnier --use-ms-ssim --use-spectral --use-gradient --tag ablE6_charb_all"
)


declare -a ABLATIONS=()
if [ -n "$ABLATION_SELECT" ]; then
    IFS=',' read -ra SEL <<< "$ABLATION_SELECT"
    for abl in "${ALL_ABL[@]}"; do
        N="${abl%%|*}"
        for s in "${SEL[@]}"; do [[ "$N" == "$s"* ]] && ABLATIONS+=("$abl"); done
    done
else
    ABLATIONS=("${ALL_ABL[@]}")
fi

echo "  Jobs: ${#ABLATIONS[@]}"


declare -a ATRQ=(); declare -a ATEQ=()
for abl in "${ABLATIONS[@]}"; do
    IFS='|' read -r NAME TRAIN_EXTRA TEST_EXTRA <<< "$abl"
    ATRQ+=("$NAME|$TRAIN_EXTRA|1")
    ATEQ+=("$NAME|$TEST_EXTRA|1")
done
ATOTAL=${#ATRQ[@]}; ADTR=0; ADTE=0


abl_train() {
    local GPU=$1 NAME=$2 EXTRA=$3 RETRY=$4
    echo "  ABL TRAIN  GPU=$GPU  $NAME"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON -m scripts.train --key "$ABLATION_KEY" \
        --epochs "$ABLATION_EPOCHS" --data-dir "$DATA_DIR" \
        --ckpt-dir "$ABL_CKPT" --results-dir "$ABL_RES" $EXTRA $LOSS_ARGS
    return $?
}
abl_test() {
    local GPU=$1 NAME=$2 EXTRA=$3 RETRY=$4
    echo "  ABL TEST   GPU=$GPU  $NAME"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON -m scripts.test --key "$ABLATION_KEY" \
        --data-dir "$DATA_DIR" --ckpt-dir "$ABL_CKPT" --results-dir "$ABL_RES" $EXTRA
    return $?
}

if [ "$SKIP_TRAIN" = false ]; then
    echo ""; echo "  Ablation Training ($ATOTAL jobs)"
    process_abl_queue "ABL_TRAIN" ATRQ ADTR $ATOTAL abl_train
else
    echo "  Skipping ablation training"
fi

if [ "$SKIP_TEST" = false ]; then
    echo ""; echo "  Ablation Testing ($ATOTAL jobs)"
    process_abl_queue "ABL_TEST" ATEQ ADTE $ATOTAL abl_test
else
    echo "  Skipping ablation testing"
fi

echo ""; echo "  ABLATIONS DONE  Trained: $ADTR/$ATOTAL  Tested: $ADTE/$ATOTAL"
echo "  Results in: $ABL_RES/"

fi