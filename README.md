# VQ-VAE from scratch (PyTorch)

An implementation of a Vector-Quantised Variational Autoencoder (VQ-VAE), based on [van den Oord et al., 2017](https://arxiv.org/abs/1711.00937), built from scratch in PyTorch and trained on MNIST and CIFAR-10. I built it during my research internship at the Intelligent Image Processing Lab, Korea University.

Everything is in [`vqvae.ipynb`](vqvae.ipynb), with training logs and reconstruction plots.

## What a VQ-VAE does

An encoder compresses each image into a small grid of vectors. Each vector is then replaced by its nearest entry in a learned **codebook**, a fixed set of 512 vectors, so the image is represented by discrete codes. A decoder rebuilds the image from those codes.

## Model

| Part | Details |
| --- | --- |
| Encoder | Two stride-2 4×4 convolutions, a 3×3 convolution, then 2 residual blocks (128 hidden channels) |
| Vector quantiser | Codebook of 512 vectors × 64 dimensions, Kaiming-uniform initialisation, straight-through gradient estimator |
| Decoder | 3×3 convolution, 2 residual blocks, then two stride-2 transposed convolutions |
| Loss | Reconstruction MSE + codebook loss + 0.25 × commitment loss |

## Training

- Adam optimiser, learning rate 3e-4, batch size 128, 10,000 steps per dataset
- MNIST: 50,000 train / 10,000 validation / 10,000 test
- CIFAR-10: 40,000 train / 10,000 validation / 10,000 test
- Trained on a Google Colab T4 GPU

## Results

Averages over the last 100 training steps:

| Dataset | Reconstruction error (MSE) | Codebook perplexity |
| --- | --- | --- |
| MNIST | 0.003 | 21.5 |
| CIFAR-10 | 0.019 | 84.5 |

**Codebook perplexity** estimates how many codebook entries the model actually uses. CIFAR-10 uses about four times as many codes as MNIST, which fits: colour photos are far more varied than handwritten digits.

## Observations

- **Early instability.** In the first few hundred steps the loss spiked (MNIST 0.15 → 0.31, CIFAR-10 1.19 → 1.74 between steps 100 and 200), and perplexity started near 1–2, meaning almost the whole codebook was unused. Both settled as training continued, and perplexity rose steadily.
- **Codebook under-use.** Even at the end, only a small share of the 512 codes is in use (about 21 on MNIST). Next steps would be resetting unused codes, updating the codebook with exponential moving averages, or using a smaller codebook.

## Run it

Open `vqvae.ipynb` in Google Colab or Jupyter with a GPU and run all cells. MNIST and CIFAR-10 download automatically through `torchvision`.
