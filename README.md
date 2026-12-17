# GANs with PyTorch

Implementations of Generative Adversarial Networks (GANs) in PyTorch for image generation.

## Notebooks

- **`vanilla_gan.ipynb`** — Vanilla GAN with fully connected Generator and Discriminator trained using `BCELoss` and Adam (`lr=0.0002`, `betas=(0.5, 0.999)`).
- **`dcgan.ipynb`** — Deep Convolutional GAN (DCGAN) using transposed convolutions in the Generator, strided convolutions + BatchNorm in the Discriminator, latent vector `Z_DIM = 100`, and Adam (`lr=2e-4`).

## Tech Stack

- Python 3.x
- PyTorch & torchvision
- Matplotlib / tqdm / Pillow

## Usage

```bash
pip install torch torchvision matplotlib tqdm pillow
jupyter notebook
```
