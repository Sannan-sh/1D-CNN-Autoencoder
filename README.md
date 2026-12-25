# 1D-CNN Autoencoder for Speech Compression

Machine Learning Project · BEE-15B · Group I

We wanted to see how much of a voice recording we could still understand if some of the bits got flipped while sending it. So we trained a 1D CNN to compress speech, passed the bits through a simulated wireless channel and had the decoder try to recover the original recording.

We compared it with PCA, MP3 and Opus. We also trained the same autoencoder twice at 8 kbps, once with channel noise and once without it, to see how much difference that made.

## Listen to the difference

You can skip the setup and open the WAV files in [results/demo](results/demo). Start with [the original recording](results/demo/clip0_original.wav), then listen to the same clip at 8 kbps with 4 dB of channel SNR.

[Autoencoder](results/demo/clip0_AE_8k_awgn4dB.wav) · [PCA](results/demo/clip0_PCA_8k_awgn4dB.wav) · [MP3](results/demo/clip0_MP3_8k_awgn4dB.wav) · [Opus](results/demo/clip0_Opus_8k_awgn4dB.wav)

## How it works

1. We use 16 kHz speech from LibriSpeech. We trim the silence at each end, adjust the volume and split the recordings into one-second clips. We keep speakers separate across training, validation and testing.
2. The encoder looks at 40 ms of speech at a time and moves ahead by 20 ms. That gives us 50 frames per second.
3. At 8 kbps we have 8,000 bits per second to work with. Dividing by 50 gives us 160 bits per frame. We use 4 bits per value, so the encoder gets to keep 40 values per frame.
4. We send those bits using BPSK. With AWGN, the channel adds random noise. With Rayleigh fading, the signal strength also varies, so some bits are harder to recover.
5. The decoder turns the received bits back into speech. During training we compare both the waveform and the frequency content with the original.

We let the model learn to reconstruct speech first. After 10% of training we start rounding each value to one of 16 levels. After 25% we start introducing channel errors.

The model is in [model.py](aecodec/model.py) and the bit flips are simulated in [channel.py](aecodec/channel.py).

## How to run it

Use Linux or Ubuntu on WSL if you're on Windows. The evaluation script uses forked workers, so use Python 3.11 or 3.12 on Linux. Run these commands in Bash from the project folder.

### 1. Set up Python

You'll need a C compiler and Python development headers for `pesq`. On Ubuntu you can install the build tools with `sudo apt install build-essential python3-dev python3-venv curl`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy cython wheel
python -m pip install -r requirements.txt
```

### 2. Download and prepare LibriSpeech

```bash
mkdir -p data/raw
curl -fL https://www.openslr.org/resources/12/train-clean-100.tar.gz | tar -xz -C data/raw
curl -fL https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz -C data/raw
python scripts/prepare_data.py --hours 110
```

The 110 hours are an upper limit so the script can use the whole `train-clean-100` set. It saves the processed clips in `data/processed`. If you just want to try training on less data, use `--hours 1` instead. You'll still need both downloads.

### 3. Train the models

The repo includes the PCA checkpoint and saved audio. The autoencoder weights are excluded by `.gitignore`. To try just the 8 kbps autoencoder, run the first command and skip to `python demo.py`.

```bash
python scripts/train_ae.py --kbps 8 --max-steps 6000
python scripts/train_pca.py
python scripts/train_ae.py --kbps 4 --max-steps 6000
python scripts/train_ae.py --kbps 16 --max-steps 6000
python scripts/train_ae.py --kbps 8 --max-steps 6000 --clean-frac 1.0 --out checkpoints/ae_8k_nochan.pt
```

The last run keeps the channel clean for all 6,000 steps. We save it separately so we can compare the two 8 kbps models.

### 4. Evaluate and listen

After training all four models, run the following commands. These regenerate the saved results, plots and audio in `results/`.

```bash
python scripts/evaluate.py --ae checkpoints/ae_4k.pt,checkpoints/ae_8k.pt,checkpoints/ae_16k.pt,checkpoints/ae_8k_nochan.pt
python scripts/make_plots.py
python scripts/demo_audio.py
```

For an interactive comparison, run `python demo.py` and press Enter to hear each version. On Linux it uses `aplay` from `alsa-utils`. If playback isn't available, open the WAV files directly.

## What we found

We tested each codec on the same 100 three-second clips. These are the average STOI scores at 8 kbps. Higher scores mean the speech is generally easier to understand.

| Codec | No errors | AWGN 4 dB | Rayleigh 10 dB |
|---|---:|---:|---:|
| Autoencoder trained with noise | 0.76 | **0.75** | **0.73** |
| Autoencoder trained without noise | 0.80 | 0.71 | 0.67 |
| PCA | 0.69 | 0.58 | 0.54 |
| MP3 | 0.86 | 0.05 | 0.03 |
| Opus | **0.95** | 0.24 | 0.17 |

Opus did best when there were no errors. At 4 dB with AWGN, its score dropped from 0.95 to 0.24. The autoencoder trained with noise went from 0.76 to 0.75.

Training with noise did cost us some quality on a clean channel. You can see it in the first two rows. The model trained without noise scored higher on clean speech, but it lost more ground once bits started flipping.

These tests simulate bit errors without extra error correction. For Opus we kept the headers and packet framing intact. MP3 starts at 8 kbps in our tests.

The [full results](results/eval_summary.csv), [plots](results/figures) and [project report](report_final.pdf) cover the other bitrates and metrics.
