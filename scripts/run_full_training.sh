#!/bin/bash
cd "$(dirname "$0")/.."
PY=.venv/bin/python
D=data/processed_full
#fit pca first with a memory limit
( ulimit -v 20000000; $PY scripts/train_pca.py --data $D > logs/train_pca_full.out 2>&1 ) || { echo PCA_FAILED; exit 1; }
#clear old logs before starting the three bitrates in parallel
rm -f results/train_log_ae_*.csv
for k in 4 8 16; do
  $PY scripts/train_ae.py --data $D --kbps $k --max-steps 6000 --max-minutes 150 --val-size 64 --threads 1 --workers 1 > logs/train_ae_${k}k.out 2>&1 &
done
#train another 8k model without channel noise for comparison
$PY scripts/train_ae.py --data $D --kbps 8 --clean-frac 1.0 --max-steps 6000 --max-minutes 150 --val-size 64 --threads 1 --workers 1 --out checkpoints/ae_8k_nochan.pt > logs/train_ae_8k_nochan.out 2>&1 &
#wait for all four runs before signalling the eval script
wait
echo ALL_TRAINING_DONE > logs/full_training.done
