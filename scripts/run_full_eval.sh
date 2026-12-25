#!/bin/bash
cd "$(dirname "$0")/.."
PY=.venv/bin/python
#wait for run_full_training.sh to write full_training.done
while [ ! -f logs/full_training.done ]; do sleep 30; done
#score the three bitrates and the clean-only model
$PY scripts/evaluate.py --data data/processed_full --ae checkpoints/ae_4k.pt,checkpoints/ae_8k.pt,checkpoints/ae_16k.pt,checkpoints/ae_8k_nochan.pt --workers 8 > logs/evaluate.out 2>&1
#make the plots and listening samples
$PY scripts/make_plots.py > logs/plots.out 2>&1
$PY scripts/demo_audio.py > logs/demo.out 2>&1
echo ALL_EVAL_DONE > logs/full_eval.done
