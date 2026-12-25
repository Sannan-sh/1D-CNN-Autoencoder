# 1D-CNN Autoencoder for Speech Compression

Machine Learning Project · BEE-15B · Group I

We wanted to see how much of a voice recording we could still understand if some of the bits got flipped while sending it. So we trained a 1D CNN to compress speech, passed the bits through a simulated wireless channel and had the decoder try to recover the original recording.

We compared it with PCA, MP3 and Opus. We also trained the same autoencoder twice at 8 kbps, once with channel noise and once without it, to see how much difference that made.

[Results](#results) | [How to run it](#how-to-run-it) | [Project report](report_final.pdf)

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

## Results

**At 8 kbps, Opus scored highest on clean speech. Our autoencoder kept more of the speech understandable as the channel got worse.** With AWGN at 4 dB, Opus dropped from 0.95 to 0.24 on the speech intelligibility test, while our autoencoder went from 0.76 to 0.75.

We used the same 100 three-second clips from LibriSpeech `test-clean` for every codec. None of these speakers were in the training set. The graphs show AWGN on the left and Rayleigh fading on the right. Moving right means fewer errors, and the last point is the clean channel.

![PESQ, STOI and output SNR at 8 kbps for AWGN and Rayleigh fading](results/figures/quality_vs_snr_8kbps.png)

### How much speech was still understandable?

STOI estimates speech intelligibility. Higher is better. AE stands for autoencoder, and the numbers in the column headings are channel SNR in dB. Both tables below are for 8 kbps.

| Codec | Clean | AWGN 8 | AWGN 6 | AWGN 4 | AWGN 0 | Rayleigh 15 | Rayleigh 10 | Rayleigh 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AE with noise training | 0.76 | 0.76 | 0.76 | **0.75** | **0.69** | **0.75** | **0.73** | **0.63** |
| AE without noise training | 0.80 | 0.79 | **0.77** | 0.71 | 0.56 | 0.73 | 0.67 | 0.48 |
| PCA | 0.69 | 0.68 | 0.65 | 0.58 | 0.44 | 0.61 | 0.54 | 0.38 |
| MP3 | 0.86 | 0.71 | 0.23 | 0.05 | 0.00 | 0.08 | 0.03 | 0.00 |
| Opus | **0.95** | **0.90** | 0.55 | 0.24 | 0.11 | 0.34 | 0.17 | 0.08 |

The two AE rows show what training with noise changed. On a clean channel we lost about 0.04 STOI. With Rayleigh fading at 0 dB we gained 0.15. Even with that gain, you can still hear distortion in the [recordings](results/demo).

### How close was the output to the original?

Output SNR compares the original speech with the reconstruction error. Higher is better. A negative value means the error had more energy than the original signal.

| Codec | Clean | AWGN 8 | AWGN 6 | AWGN 4 | AWGN 0 | Rayleigh 15 | Rayleigh 10 | Rayleigh 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AE with noise training | 6.48 | 6.48 | 6.38 | **5.94** | **3.83** | **6.14** | **5.51** | **2.27** |
| AE without noise training | 7.61 | **7.57** | **7.01** | 5.18 | 0.20 | 5.93 | 3.82 | -2.05 |
| PCA | 5.40 | 5.35 | 4.92 | 3.40 | -0.91 | 4.01 | 2.27 | -2.85 |
| MP3 | **10.48** | 5.94 | -1.98 | -2.88 | -0.41 | -2.97 | -2.71 | 0.00 |
| Opus | 6.11 | 3.75 | -3.90 | -7.09 | -8.90 | -6.16 | -8.05 | -8.27 |

At 0 dB with Rayleigh fading, training with noise took the output SNR from -2.05 dB to 2.27 dB. The architecture and bitrate stayed the same.

### Sound quality at different bitrates

PESQ estimates how good the audio sounds. Our target was above 3.0 at 8 kbps. On a clean channel the noise-trained AE scored 1.29, PCA scored 1.32, MP3 scored 1.50 and Opus scored 2.66. We missed that target even though the words were often still understandable.

![PESQ at 4, 8 and 16 kbps on clean, AWGN and Rayleigh channels](results/figures/pesq_vs_bitrate.png)

The spectrogram below shows where the model struggled. Most of the energy it recovered was below 1 kHz. Compare the upper frequencies in the original clip with the autoencoder output.

![Spectrograms of the original and decoded speech at 8 kbps](results/figures/spectrograms_8kbps.png)

<details>
<summary>See the full results at 4 and 16 kbps</summary>

MP3 starts at 8 kbps in our setup, so the 4 kbps graph includes its 8 kbps result for reference.

![Speech quality and intelligibility at 4 kbps](results/figures/quality_vs_snr_4kbps.png)

![Speech quality and intelligibility at 16 kbps](results/figures/quality_vs_snr_16kbps.png)

</details>

### Reconstruction error on a clean channel

We also tested the AE and PCA on 2,000 one-second clips. Lower MSE and RMSE mean smaller sample errors. Here we calculated SNR across the whole set, which is why it differs from the average over the 100 longer clips above.

| Model | kbps | MSE | RMSE | Output SNR (dB) |
|---|---:|---:|---:|---:|
| AE with noise training | 4 | 0.00511 | 0.0715 | 4.08 |
| PCA | 4 | 0.00554 | 0.0744 | 3.73 |
| AE with noise training | 8 | 0.00302 | 0.0550 | 6.36 |
| AE without noise training | 8 | 0.00242 | 0.0492 | 7.32 |
| PCA | 8 | 0.00376 | 0.0613 | 5.42 |
| AE with noise training | 16 | 0.00235 | 0.0485 | 7.45 |
| PCA | 16 | 0.00304 | 0.0551 | 6.34 |

The noise-trained AE had lower MSE than PCA at all three bitrates. At 8 kbps the model trained without noise had the smallest error on this clean test.

[Scores for each clip](results/eval_raw.csv) | [Average scores](results/eval_summary.csv) | [Reconstruction errors](results/test_regression.csv)

## How we trained and tested it

We split the 251 speakers in `train-clean-100` into 226 for training (90.6 hours) and 25 for validation (10 hours). Each batch had 16 random half-second crops. We varied the volume during training.

The encoder uses six residual blocks with dilated 1D convolutions and 512 channels. The decoder uses another six blocks and combines overlapping frames to rebuild the waveform. The model has about 13.4 million parameters.

| Target bitrate | Bits available per frame | AE values at 4 bits each | PCA components × bits each |
|---|---:|---:|---:|
| 4 kbps | 80 | 20 | 26 × 3 |
| 8 kbps | 160 | 40 | 40 × 4 |
| 16 kbps | 320 | 80 | 64 × 5 |

For PCA we [tried different combinations](results/pca_allocation_search.json) and kept the one with the best validation SNR. At 4 kbps, 26 components use 78 of the 80 available bits.

### Training curves

We trained each model for 6,000 steps on a four-core laptop CPU. The four runs took about 130 minutes running in parallel. We used AdamW with a learning rate of 0.0005, a 500-step warmup and cosine decay.

The [loss](aecodec/losses.py) was `1000 × MSE + multi-resolution STFT loss`. MSE compares audio samples. The STFT term compares the frequency content using four window sizes from 256 to 2,048 samples. We let gradients pass straight through rounding and bit flips so the encoder could still learn.

![Training loss and validation SNR on clean audio and AWGN at 4 dB](results/figures/training_curves.png)

We also tried [20 hours of speech from 69 speakers](results/v1_20h_69spk). Using the full dataset made little difference within 6,000 steps. The [Colab notebook](notebooks/colab_train.ipynb) is set up for a longer run with 768 channels and 40,000 steps. The results above are from the CPU runs.

### What happens to the bits?

During noisy training we randomly picked AWGN or Rayleigh fading for each clip with equal probability and sampled the channel SNR between 0 and 20 dB. At 0 dB, the expected bit error rate is about 7.9% for AWGN and 14.6% for Rayleigh fading.

![Theoretical BPSK bit error rate for AWGN and Rayleigh fading](results/figures/ber_vs_snr.png)

A few things matter when reading these results.

- We simulated raw bit errors without extra error correction. A system that spends some of its bitrate on protecting the data could give different results.
- Every MP3 bit went through the channel. For Opus we protected the setup headers and Ogg framing and only changed the audio payload. We measured each codec's delay on a clean decode before lining it up with the original.
- At high error rates some decodes were mostly silence or short bursts of noise. Failed PESQ measurements get a score of 1.0 in [metrics.py](aecodec/metrics.py), so small differences near that score are hard to interpret.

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
