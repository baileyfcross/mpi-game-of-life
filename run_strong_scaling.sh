#!/bin/bash
set -euo pipefail

module load xl_r spectrum-mpi cuda

RESULTS_FILE=${RESULTS_FILE:-life_strong_results.csv}
LOG_FILE=${LOG_FILE:-life_strong.log}

WIDTH=${WIDTH:-4096}
HEIGHT=${HEIGHT:-4096}
GENERATIONS=${GENERATIONS:-200}
INIT_MODE=${INIT_MODE:-random}
OVERLAP=${OVERLAP:-0}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-0}

RANKS_LIST=(1 2 4 8 16 32)

rm -f "${RESULTS_FILE}" "${LOG_FILE}"
echo "width,height,generations,init_mode,overlap,checkpoint_every,ranks,seconds,status" > "${RESULTS_FILE}"

for r in "${RANKS_LIST[@]}"; do
    echo "Strong scaling run with ranks=${r}" | tee -a "${LOG_FILE}"

    TMP_OUT=$(mktemp)
    TMP_ERR=$(mktemp)

    if mpirun --bind-to core -np "${r}" \
      ./life \
      -W "${WIDTH}" \
      -H "${HEIGHT}" \
      -G "${GENERATIONS}" \
      -i "${INIT_MODE}" \
      -o "${OVERLAP}" \
      -c "${CHECKPOINT_EVERY}" \
      > "${TMP_OUT}" 2> "${TMP_ERR}"
    then
        cat "${TMP_ERR}" >> "${LOG_FILE}"
        tail -n 1 "${TMP_OUT}" >> "${RESULTS_FILE}"
    else
        cat "${TMP_OUT}" >> "${LOG_FILE}"
        cat "${TMP_ERR}" >> "${LOG_FILE}"
        echo "${WIDTH},${HEIGHT},${GENERATIONS},${INIT_MODE},${OVERLAP},${CHECKPOINT_EVERY},${r},NA,Error" >> "${RESULTS_FILE}"
    fi

    rm -f "${TMP_OUT}" "${TMP_ERR}"
done