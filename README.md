<div align="center">

# Vision Transformer in PyTorch

</div>

> **Problem.** How can a Transformer classify an image once the pixels are represented as a sequence?
>
> **Answer.** Split the image into patches and learn an embedding for each patch. Add positional embeddings and a classification token, then run self-attention over the full sequence. A linear layer turns the final classification token into class logits.

<div align="center">

**Explore the implementation** · [CIFAR-10 notebook](VIT.ipynb) · [Saved training run](VIT_from_Scratch_Pytorch._CIFAR_10ipynb) · [Tiny ImageNet experiment](VIT_Mini_ImageNetSEt%20%281%29.py)

</div>

## From pixels to classes

The CIFAR-10 model divides a **32 × 32 RGB image** into **64 patches**, each **4 × 4 pixels**. A strided convolution projects each patch into a 256-dimensional token. The model learns both the classification token and positional embeddings, then applies six encoder blocks with eight attention heads each.

```mermaid
flowchart LR
    A["32 × 32 RGB image"] --> B["64 patch tokens"]
    B --> C["Add class token and positions"]
    C --> D["6 Transformer encoder blocks"]
    D --> E["Normalize and read class token"]
    E --> F["10 class logits"]
    classDef pixels fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef encoder fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef head fill:#dcfce7,stroke:#16a34a,color:#14532d
    class A,B pixels
    class C,D encoder
    class E,F head
```

The notebook builds the classifier from PyTorch layers, including `nn.MultiheadAttention`. The Tiny ImageNet variant spells out the query, key, and value projections and the scaled dot-product attention calculation.

## What the repository shows

The saved CIFAR-10 notebook records **one 20-epoch CUDA run** on 50,000 training and 10,000 test images. The final epoch reached **64.10% test accuracy** and **90.97% training accuracy**. The gap shows that the model fit the training images much better than it generalized to the test set. [View the saved metrics, accuracy curves, and prediction grid](VIT_from_Scratch_Pytorch._CIFAR_10ipynb).

| Saved epoch | Training accuracy | Test accuracy |
| :--- | ---: | ---: |
| 1 | 39.15% | 48.21% |
| 13 | 82.39% | 64.16% |
| 20 | 90.97% | 64.10% |

Test accuracy was logged each epoch. Epoch 13 was the highest observed test score, and the final-epoch score above gives the result at the configured training limit. The repository includes no trained checkpoint or multi-seed comparison.

## Run or inspect

- **CIFAR-10** · Open [`VIT.ipynb`](VIT.ipynb) in Jupyter. Install PyTorch and TorchVision for your environment, plus NumPy, Matplotlib, and tqdm. The notebook downloads CIFAR-10 into `data/` and selects CUDA when available. Run all cells for training and evaluation. To inspect the earlier run in Jupyter, copy the [saved notebook](VIT_from_Scratch_Pytorch._CIFAR_10ipynb) to a filename ending in `.ipynb`.
- **Tiny ImageNet** · The [experiment source](VIT_Mini_ImageNetSEt%20%281%29.py) configures 64 × 64 images, 16 × 16 patches, and 200 output classes. It contains IPython shell commands and reorganizes the extracted validation files. Use a fresh dataset copy and an IPython notebook environment to explore it. There are no saved Tiny ImageNet metrics in this repository.

## Credits and license

Implementation by Abdul Basit. The architecture follows the Vision Transformer introduced by Dosovitskiy et al. [Original paper](https://arxiv.org/abs/2010.11929) · [MIT license](LICENSE)
