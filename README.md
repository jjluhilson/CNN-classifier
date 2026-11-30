# Food-101 Classification with Custom ResNets

A PyTorch computer vision project developed for the deep learning course at Imperial College London. The work covers implementing core tensor operations, training residual networks from scratch, and evaluating generalisation across real food photographs and synthetic images.

The best model achieved **74.86% top-1 test accuracy across 101 food classes**, compared with a baseline of **13.49%** achieved with a basic ResNet-18 model. It uses a custom ResNet-50 trained for 30 epochs with data augmentation and **no pretrained weights**.

**Explore:** [Coursework notebook](dl_cw_1.ipynb) · [Best training configuration](experiments/train_resnet50_30_epochs.py) · [Try the model](#classify-an-image)

## Results

The models were evaluated on the **25,250-image Food-101 test split**. Hot dog recall is measured on its 250 hot dog images.

| Experiment | Top-1 test accuracy | Hot dog recall | Checkpoint |
| :--- | ---: | ---: | :--- |
| ResNet-18 baseline | 13.49% | 7.60% | [baseline.pt](checkpoints/baseline.pt) |
| ResNet-18 with augmentation | 31.30% | 18.80% | [augmented.pt](checkpoints/augmented.pt) |
| Custom ResNet-50, 10 epochs | 57.07% | 59.20% | [resnet50_10_epochs.pt](checkpoints/resnet50_10_epochs.pt) |
| Custom ResNet-50, 20 epochs | 69.18% | 61.60% | [resnet50_20_epochs.pt](checkpoints/resnet50_20_epochs.pt) |
| **Custom ResNet-50, 30 epochs** | **74.86%** | **68.40%** | [resnet50_30_epochs.pt](checkpoints/resnet50_30_epochs.pt) |

![Recorded Food-101 test accuracy and hot dog recall for each experiment](results/figures/model_comparison.png)

The final model correctly classified **18,902 of 25,250** test images, including **171 of 250** hot dogs. Its top-1 accuracy was **61.37 percentage points** [above the baseline](results/test_accuracies.txt).

### Generalisation to synthetic hot dogs

Hot dog recall fell from **68.40%** on real Food-101 images to **35.70% (357 of 1,000)** on synthetic images, a **32.70 percentage point** drop. The synthetic set contains only hot dogs, and shows a substantial generalisation gap despite dataset augmentation.

## Approach

### Coursework layer exercises

The coursework involved implementing forward passes for 2D convolution, max pooling, a linear layer, and batch normalisation using basic tensor operations. All four implementations passed the supplied coursework tests. These standalone exercises are separate from the ResNet classifier, which uses PyTorch's built-in layers within custom residual blocks.

### Best classifier

The final model uses bottleneck residual blocks arranged as **[3, 4, 6, 3]**, batch normalisation, ReLU activations, global average pooling, and a 101-class linear head.

| Setting | Final configuration |
| :--- | :--- |
| Trainable parameters | 23,714,981 |
| Training duration | 30 epochs |
| Optimiser | Adamax, learning rate 0.001, weight decay 0.000001 |
| Batch size | 32 |
| Loss | Cross-entropy |
| Input size | 256 × 256 RGB |
| Training transforms | Random resized crop, horizontal flip, rotation up to 30°, colour jitter |
| Test transforms | Resize, centre crop, ImageNet mean/std normalisation |

The dataset wrapper duplicates 20% of the original training images and applies random transforms to all samples. A 90/10 split produces **81,810 training entries** and **9,090 validation entries**. Preliminary ResNet-18 experiments explored learning rate, weight decay, and batch size; the retained settings were used for the ResNet-50 runs.

### Inspecting learned features

Forward hooks capture activations at `conv1` and `layer4`. The figures compare the first 16 channels for the same input image.

| Initial convolution (`conv1`) | Final residual stage (`layer4`) |
| :---: | :---: |
| ![First 16 initial convolution feature maps](results/figures/conv1_features.png) | ![First 16 final residual stage feature maps](results/figures/layer4_features.png) |

## Evaluation notes

Results are from single runs evaluated on the separate Food-101 test split. Validation uses random training transforms, and duplicating images before the train/validation split allows source images into both subsets. A follow-up would split source images before augmentation, use deterministic validation transforms, and repeat runs with multiple seeds.

## Reproducibility

### Environment setup

**Python >= 3.10** is required. Install the pinned dependencies in `requirements.txt` using these commands from the repository root in a Linux/macOS shell:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Classify an image

Run [predict.py](predict.py) with the path to a food image:

```bash
python predict.py sample_images/hot_dog.jpg
```

Expected output:

```text
Prediction: hot dog (92.5%)
```

The command loads `checkpoints/resnet50_30_epochs.pt`, applies the test preprocessing, and runs on CUDA when available or CPU otherwise. No dataset download is required. Replace the path to classify your own image. For more Food-101 images, follow the **Downloading food-101 dataset** section in the [coursework notebook](dl_cw_1.ipynb).

### Open the notebook and prepare data

Install JupyterLab and initialise the coursework utilities:

```bash
python -m pip install jupyterlab
git submodule update --init icl_dl_cw2_utils
python -m jupyterlab dl_cw_1.ipynb
```

Keep `WORKING_ENV = 'LABS'`, which uses the repository root. Run the initialisation cells, then the two cells under **Downloading food-101 dataset** in Part 2. They download/extract Food-101 and create the original train/test split using its metadata. Data preparation uses `wget`, `tar`, `awk`, and `find`.

The resulting paths must be:

```text
food-101/
├── train/<class>/*.jpg
├── test/<class>/*.jpg
└── meta/labels.txt
```

Datasets are excluded from Git. A CUDA GPU is recommended for full evaluation and training.

### Evaluate the saved checkpoint

1. After preparing the data, run the Part 2 cells up to **Actual training**, including the data loaders, **Define ResNet-50**, and evaluation helpers. Part 1 is not required for classifier evaluation.
2. Skip **Actual training**. In **Load the saved weights into the model**, use this CPU/GPU-compatible version of the loading cell:

   ```python
   model = MyResNet()
   checkpoint = os.path.join(content_path, 'checkpoints', 'resnet50_30_epochs.pt')
   model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
   model = model.to(device=device)
   ```

3. Run **Network Performance** to evaluate `loader_test`. Expected result: **18,902 / 25,250** correct (**74.86%**). The helper prints “val set” for every loader.
4. Optionally run **Q2.2: Out of distribution evaluation**. Its dataset loader downloads the synthetic hot dog data separately.

### Retrain the final configuration

After data preparation, run:

```bash
python experiments/train_resnet50_30_epochs.py
```

This trains for 30 epochs and reports validation accuracy. **It overwrites `checkpoints/resnet50_30_epochs.pt`**, so copy the supplied checkpoint elsewhere first if you want to retain it. Use the notebook workflow above to evaluate the new weights on the test set.

### Reproducibility notes

- The training script defines the final 30-epoch configuration. The notebook's **Actual training** cell currently specifies 10 epochs, while its retained output contains the 30-epoch log.
- PyTorch is seeded with `90`, but Python's `random` module, which selects duplicated images, is unseeded. Deterministic GPU execution is not configured, so retraining is not guaranteed to reproduce the exact recorded scores.
- The supplied synthetic dataset loader selects its test subset from an unsorted file listing, so subset membership may vary across filesystems.
- To rerun the public layer checks, define the four Part 1 layers and run their `grader.check(...)` cells or `grader.check_all()`. These checks cover the tensor operations, not classifier accuracy.

## Repository layout

```text
├── dl_cw_1.ipynb       # Coursework, analysis, and saved outputs
├── predict.py          # Single-image prediction with the best checkpoint
├── sample_images/      # Ten demonstration images
├── requirements.txt    # Pinned coursework dependencies
├── experiments/        # Training configurations and batch size tuning
├── checkpoints/        # Baseline, tuning, and final model weights
├── results/            # Recorded metrics, figures, and original grader log
├── tests/              # Supplied public Otter layer checks
└── icl_dl_cw2_utils/    # External coursework utilities (Git submodule)
```

## Coursework context

The supplied material includes the notebook structure, public tests, and [external utilities](https://github.com/bkainz/icl_dl_cw2_utils). The completed work includes the tensor operation implementations, classifier adaptations, augmentation pipeline, training experiments, and written analysis.
