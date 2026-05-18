# Collaborative Transformer Attention U-Net (CTAUNet)

This repository provides the PyTorch implementation of the Collaborative Transformer Attention U-Net (CTAUNet) architecture.

## Architecture Description

The model extracts hierarchical features from input images using an EfficientNet-B2 encoder. It processes global context through a Transformer bottleneck mechanism. The decoder fuses upsampled representations with encoder features to generate dense predictions. The channel attention module filters features prior to concatenation to improve representation quality.

## Repository Structure

The implementation separates the architecture into distinct functional modules:
* `attention.py`: Contains the `ChannelAttention` module.
* `blocks.py`: Contains convolution and upsampling operations.
* `bottleneck.py`: Contains the `TransformerBottleneck` implementation.
* `model.py`: Integrates modules into the full `CTAUNet` class.
* `dataset.py`: Handles data loading for images and masks.
* `train.py`: Executes the model training routine.
* `test.py`: Evaluates the model on test data.

## Requirements

The implementation relies on the following libraries:
* torch
* torchvision
* timm
* Pillow

## Execution

### Dataset Structure

Format the target dataset directory as follows:
```text
dataset/
├── images/
│   ├── img1.png
│   └── img2.png
└── masks/
    ├── img1.png
    └── img2.png
```

### Training

Execute the training script and specify the dataset path:
```bash
python train.py --dataset_path path/to/dataset --batch_size 8 --epochs 20 --lr 0.0001
```

### Testing

Evaluate the model using the test dataset and the saved weights:
```bash
python test.py --dataset_path path/to/test_dataset --weights ctaunet_weights.pth
```

## Reference

Cite the corresponding publication when using this code:

```bibtex
@article{punn2025ctaunet,
  title={CTAUNet: Improved retinal blood vessel segmentation with collaborative transformer attention U-Net},
  author={Punn, Narinder Singh and Kumar, Sunil},
  journal={Neural Computing and Applications},
  volume={37},
  number={20},
  pages={15705--15718},
  year={2025},
  publisher={Springer}
}
```