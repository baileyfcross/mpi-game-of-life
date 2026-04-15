#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --time=00:30:00
#SBATCH --job-name=life_mpi_cuda
#SBATCH --output=life_mpi_cuda.out
#SBATCH --partition=el8-rpi

set -euo pipefail

module load xl_r spectrum-mpi cuda

chmod +x build_life.sh
./build_life.sh

RESULTS_FILE=${RESULTS_FILE:-life_results.csv}
LOG_FILE=${LOG_FILE:-life_readable.log}
NPROCS=${SLURM_NPROCS:-${SLURM_NTASKS:-4}}

INIT_MODE=${INIT_MODE:-random}
OVERLAP=${OVERLAP:-0}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-0}

GRID_SIZES=(128 256 512 1024 2048)
GENERATIONS_LIST=(10 20 50 100 200)

rm -f "${RESULTS_FILE}" "${LOG_FILE}"
echo "width,height,generations,init_mode,overlap,checkpoint_every,ranks,seconds,status" > "${RESULTS_FILE}"

for gsize in "${GRID_SIZES[@]}"; do
    if (( gsize % 2 != 0 )); then
        echo "Skipping non-even grid size ${gsize}" >> "${LOG_FILE}"
        continue
    fi

    for gens in "${GENERATIONS_LIST[@]}"; do
        echo "Running width=${gsize}, height=${gsize}, generations=${gens}" | tee -a "${LOG_FILE}"

        TMP_OUT=$(mktemp)
        TMP_ERR=$(mktemp)

        if mpirun --bind-to core -np "${NPROCS}" \
          ./life \
          -W "${gsize}" \
          -H "${gsize}" \
          -G "${gens}" \
          -i "${INIT_MODE}" \
          -o "${OVERLAP}" \
          -c "${CHECKPOINT_EVERY}" \
          > "${TMP_OUT}" 2> "${TMP_ERR}"
        then
            cat "${TMP_ERR}" >> "${LOG_FILE}"

            CSV_ROW=$(tail -n 1 "${TMP_OUT}")

            if [ -n "${CSV_ROW}" ]; then
                echo "${CSV_ROW}" >> "${RESULTS_FILE}"
            else
                echo "${gsize},${gsize},${gens},${INIT_MODE},${OVERLAP},${CHECKPOINT_EVERY},${NPROCS},NA,Error" >> "${RESULTS_FILE}"
                echo "No CSV row produced for width=${gsize}, generations=${gens}" >> "${LOG_FILE}"
            fi
        else
            cat "${TMP_OUT}" >> "${LOG_FILE}"
            cat "${TMP_ERR}" >> "${LOG_FILE}"
            echo "${gsize},${gsize},${gens},${INIT_MODE},${OVERLAP},${CHECKPOINT_EVERY},${NPROCS},NA,Error" >> "${RESULTS_FILE}"
        fi

        rm -f "${TMP_OUT}" "${TMP_ERR}"
    done
done