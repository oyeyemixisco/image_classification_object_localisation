
# Multi-Label Image Classification and Weakly Supervised Object Localisation

This project explores how image-level annotations can be used to identify and localise objects without pixel-level supervision during training.

ResNet-18 is used for multi-label classification, while Grad-CAM generates class activation maps and segmentation pseudo-masks.



<img width="2065" height="628" alt="image" src="https://github.com/user-attachments/assets/462dc27d-43e3-4ce1-b405-f2f8aa5675db" />

<img width="2065" height="628" alt="image" src="https://github.com/user-attachments/assets/5d5cced0-c354-4c60-8fce-f66e2658b181" />



## Technologies

Python, PyTorch, ResNet-18, Grad-CAM, NumPy, Scikit-learn and Matplotlib.

## Dataset

Two datasets were used:

- Synthetic dataset: 160 images containing geometric shapes.
- PASCAL VOC 2012: A subset of 150 images, with 100 for training and 50 for validation.

Pixel-level annotations are used only for evaluation.

## Installation

```bash
pip install -r requirements.txt
```

## Running the project

Run the synthetic experiment:

```bash
python experiment.py --epochs 6
```

Download a subset of PASCAL VOC 2012:

```bash
python download_voc_subset.py --train 100 --val 50
```

Train and evaluate the model:

```bash
python experiment.py \
  --kind voc \
  --root data/VOCsubset \
  --out results/voc \
  --size 224 \
  --epochs 10 \
  --batch 16 \
  --pretrained
```

## Results

| Metric | Synthetic | PASCAL VOC |
|---|---:|---:|
| Classification mAP | 99.97% | 42.27% |
| Macro F1-score | 99.45% | 17.90% |
| Foreground mIoU | 20.37% | 3.36% |

For PASCAL VOC, the training loss decreased from 0.4424 to 0.0344 over 10 epochs.

[Full evaluation results](results/voc/metrics.json)

## Visual Results

Original images, predicted pseudo-masks and ground-truth segmentation masks.

![Example 1](results/voc/example_1.png)

![Example 2](results/voc/example_2.png)

![Example 3](results/voc/example_3.png)

## Discussion

The results highlight the limitations of Grad-CAM for precise object segmentation, particularly when training data are limited.

Further work could explore larger training subsets, class balancing, improved activation maps and pseudo-mask refinement.

## Testing

```bash
python -m pytest -q
```

## References

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [Grad-CAM](https://arxiv.org/abs/1610.02391)
- [PASCAL VOC 2012](https://host.robots.ox.ac.uk/pascal/VOC/voc2012/)

