import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import SegmentationDataset
from model import CTAUNet

def test(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CTAUNet(num_classes=1).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    
    image_dir = os.path.join(args.dataset_path, 'images')
    mask_dir = os.path.join(args.dataset_path, 'masks')
    
    dataset = SegmentationDataset(image_dir, mask_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            total_loss += loss.item()
            
    print(f"Evaluation Loss: {total_loss/len(dataloader):.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True, help='Path to test dataset directory')
    parser.add_argument('--weights', type=str, required=True, help='Path to model weights file')
    args = parser.parse_args()
    test(args)