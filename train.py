import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import SegmentationDataset
from model import CTAUNet

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CTAUNet(num_classes=1).to(device)
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    
    image_dir = os.path.join(args.dataset_path, 'images')
    mask_dir = os.path.join(args.dataset_path, 'masks')
    
    dataset = SegmentationDataset(image_dir, mask_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{args.epochs}], Loss: {epoch_loss/len(dataloader):.4f}")
        
    torch.save(model.state_dict(), 'ctaunet_weights.pth')
    print("Training process completes. Weights save to ctaunet_weights.pth")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True, help='Path to dataset directory')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size parameter')
    parser.add_argument('--epochs', type=int, default=20, help='Total training epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate parameter')
    args = parser.parse_args()
    train(args)