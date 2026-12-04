#!/bin/bash
# Detect and decode lineage-tracing molecules with the PSF-mixture decoder. Replaces detect-spots + decode-spots (EM)
# for barcoded amplicons. Roughly 4-7 min and 35-40 GB per 2304x2304x30 FOV with 17 rounds on 8 CPUs.
#
# No sample-specific settings: everything that used to be tuned is measured.
#   1. pass 1: decode-psf on ~10 FOVs spread over the sample            (this script, CALIBRATE=1)
#   2. fishtank calibrate-psf: pool them into a calibration (kernel, illumination maps, ON/OFF levels)
#   3. decode-psf --calibration on every FOV                            (this script, CALIBRATE=0)
#   4. fishtank score-spots: q-values from the decoys (filter at intBC_q <= 0.01 instead of distance/intensity)
#
# Submit all four at once with dependencies:
#   p1=$(sbatch --parsable --array=0,10,20,30,40,50,60,70,80,90 --export=ALL,CALIBRATE=1 decode_psf.slurm)
#   c=$(sbatch --parsable --dependency=afterany:$p1 --wrap "fishtank calibrate-psf -i ../calibration_pass/ -o ../calibration/" \
#        --job-name=calibrate_psf --mem=16gb --partition=20 --output ../log/%x_%j.out)
#   d=$(sbatch --parsable --dependency=afterok:$c --export=ALL,CALIBRATE=0 decode_psf.slurm)
#   sbatch --dependency=afterok:$d --wrap "fishtank score-spots -i ../spots/ -o ../scored_spots.csv" \
#        --job-name=score_spots --mem=32gb --partition=20 --output ../log/%x_%j.out
# (afterany for calibrate-psf: a pass-1 FOV without tissue must not block it; calibrate-psf leaves such FOVs out.)
#SBATCH --job-name=decode_psf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48gb
#SBATCH --partition=20
#SBATCH --output ../log/%x_%a_%j.out
#SBATCH --array=0-106%40

IMG_PATH=$(head -n 1 ../image_path.txt | sed 's/\r//g' | tr -d '\n')
# Strategy: one codebook row (method psf_mixture or expectation_maximization, with whitelist) + logistic_regression rows
STRATEGY="decoding_strategy.csv"

if [ "${CALIBRATE:-0}" = "1" ]; then
    OUT=../calibration_pass/
    EXTRA=""
else
    OUT=../spots/
    EXTRA="--calibration ../calibration/"
fi

source activate fishtank

fishtank decode-psf \
    --fov ${SLURM_ARRAY_TASK_ID} \
    --input ${IMG_PATH} \
    --output ${OUT} \
    --strategy ${STRATEGY} \
    --color_usage color_usage.csv \
    --ref_series H0R1 \
    --reg_bit beads \
    --threads 8 ${EXTRA}

# Decoys: --decoys defaults to 64 off-whitelist codewords from the codebook (needed by score-spots and to keep
# debris out of the level estimates). A FOV without molecules writes empty output instead of failing.
#
# Afterwards: redo the LM calls with experiment-wide color normalization (strategy with only the
# logistic_regression rows), assign molecules to cells, and optionally re-score only the molecules that will be used:
# fishtank decode-spots -i ../scored_spots.csv -s lm_strategy.csv -o ../decoded_spots.csv --color_usage color_usage.csv
# fishtank assign-spots -i ../decoded_spots.csv -p ../polygons.json -o ../decoded_spots.csv \
#     --max_dist 20 --z_column global_z --cell_fill 0
# fishtank score-spots -i ../decoded_spots.csv --codewords ../spots/codewords.csv -o ../decoded_spots.csv \
#     --query "cell.notna()"
