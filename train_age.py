import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import copy

from utils.dataloaders import UTKFaceDataset
from utils.transforms import get_transforms
from model import AgeEstimator

class SubsetWrapper(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
    def __getitem__(self, idx):
        img, label, age = self.subset[idx]
        if self.transform:
            img = self.transform(img)
        return img, label, age
    def __len__(self):
        return len(self.subset)

def train_model(args):
    # Device configuration
    if args.device == 'mps' and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon) acceleration.")
    elif args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA acceleration.")
    else:
        device = torch.device("cpu")
        print("Using CPU.")

    # Create directory for checkpoints
    os.makedirs(os.path.dirname(args.checkpoint_path), exist_ok=True)

    # Dataset and Dataloaders
    full_dataset = UTKFaceDataset(root_dir=args.data_dir, transform=None, num_bins=args.num_bins)
    
    if len(full_dataset) == 0:
        print("No images found. Exiting.")
        return

    # Split into train/val
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Re-init dataset with None transform
    base_dataset = UTKFaceDataset(root_dir=args.data_dir, transform=None, num_bins=args.num_bins)
    train_subset, val_subset = random_split(base_dataset, [train_size, val_size])
    
    train_loader = DataLoader(
        SubsetWrapper(train_subset, get_transforms('train', args.img_size)), 
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        SubsetWrapper(val_subset, get_transforms('val', args.img_size)), 
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # Model
    print(f"Initializing model: {args.model_name}...")
    model = AgeEstimator(num_bins=args.num_bins, pretrained=True, backbone_name=args.model_name)
    model = model.to(device)

    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    print(f"Starting training for {args.epochs} epochs...")

    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        print("-" * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = val_loader

            running_loss = 0.0
            running_corrects = 0
            running_mae = 0.0
            total_samples = 0

            # Iterate over data
            for inputs, labels, ages in tqdm(dataloader, desc=phase):
                inputs = inputs.to(device)
                labels = labels.to(device)
                ages = ages.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # Statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                # Calculate MAE
                # Use Expectation Regression for age prediction
                # We need to compute it manually here or use model.predict_age (but that does forward again)
                # Let's use the outputs (logits) directly
                
                # prob = softmax(outputs)
                # age = sum(prob * indices)
                probs = torch.softmax(outputs, dim=1)
                expected_ages = torch.sum(probs * torch.arange(args.num_bins).to(device), dim=1)
                
                running_mae += torch.sum(torch.abs(expected_ages - ages.float()))
                
                total_samples += inputs.size(0)

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / total_samples
            epoch_acc = running_corrects.float() / total_samples
            epoch_mae = running_mae / total_samples

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} MAE: {epoch_mae:.4f}")

            # Deep copy the model
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), args.checkpoint_path)
                print(f"New best model saved with Acc: {best_acc:.4f}")

    print(f"Training complete. Best Val Acc: {best_acc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Age Detection Model")
    parser.add_argument("--data_dir", type=str, default="data/UTKFace", help="Path to dataset")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--img_size", type=int, default=224, help="Image size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--num_bins", type=int, default=101, help="Number of age bins")
    parser.add_argument("--device", type=str, default="mps", help="Device (mps, cuda, cpu)")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of dataloader workers")
    parser.add_argument("--model_name", type=str, default="efficientnet_v2_l", help="Model backbone: mobilenet_v2, efficientnet_v2_l, vit_l_16")
    parser.add_argument("--checkpoint_path", type=str, default="models/best_age_model.pth", help="Path to save model")

    args = parser.parse_args()
    train_model(args)
