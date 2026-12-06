# Data Documentation – FashionMNIST Dataset & Preprocessing

## 1. Dataset Origin & Properties

FashionMNIST is a benchmark dataset released by Zalando Research in 2017 as a direct drop-in replacement for the classic MNIST dataset:
- **Sample Count:** 70,000 grayscale (single-channel) images.
- **Image Resolution:** 28×28 pixels (784 pixels per image).
- **Original Pixel Range:** Integers in `[0, 255]`.
- **Class Count:** Exactly 10 balanced clothing/accessory classes (7,000 images per class).

| ID | Class Name | Category Group | Visual Characteristics |
|---|---|---|---|
| `0` | T-shirt/top | Top | Crew or V-neck, short sleeves, straight torso |
| `1` | Trouser | Bottom | Full-length pants with clear vertical leg lines |
| `2` | Pullover | Top / Knitwear | Long sleeves, thick hem and cuffs |
| `3` | Dress | Full-body | Extended skirt/hem flaring downward |
| `4` | Coat | Outerwear | Long silhouette, lapels, thicker front panels |
| `5` | Sandal | Footwear | Open toe/heel with horizontal straps and low sole |
| `6` | Shirt | Top | Collared shirt with a vertical button placket |
| `7` | Sneaker | Footwear | Low-top athletic shoe with thick sole and laces |
| `8` | Bag | Accessory | Rectangular/trapezoidal body with top handle |
| `9` | Ankle boot | Footwear | Ankle-high boot shaft with thick sole |

## 2. Data Processing & Splitting Pipeline

### 2.1 Preprocessing (Transforms)
The pipeline applies standard tensor conversion:
```python
transforms.ToTensor()
```
This operation automatically:
1. Converts NumPy / PIL Image `[H, W]` into a PyTorch Tensor `[C, H, W] = [1, 28, 28]`.
2. Divides all pixel values by 255.0, rescaling into `[0.0, 1.0]` with dtype `torch.float32`.

### 2.2 Data Splitting Strategy
- **Train Set (54,000 samples - 77.1%):** Used to train model weights.
- **Validation Set (6,000 samples - 8.6%):** Used to monitor loss and accuracy after each epoch and select the best checkpoint.
- **Test Set (10,000 samples - 14.3%):** Preserves the original Zalando Research test split, loaded only once for final evaluation.
- **Reproducibility:** Fixed `seed = 42`. Generates `outputs/split_indices.json`, guaranteeing `set(train_indices).isdisjoint(val_indices) == True`.

## 3. Data Stage Artifacts
Running `python src/01_prepare_data.py` automatically generates:
- `outputs/split_indices.json`: Index arrays for the train and validation splits.
- `outputs/data_summary.json`: Tensor shape `[1, 28, 28]`, batch shape `[64, 1, 28, 28]`, and pixel min/max report.
- `outputs/class_distribution.csv`: Per-class sample counts across all 3 splits.
- `outputs/reports/data_report.json`: Structured JSON summary for acceptance checks.
- `outputs/sample_images.png`: Sample grid illustrating representative images across all 10 classes.
