import argparse
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import numpy as np

from utils.dataloaders import UTKFaceDataset
from utils.transforms import get_transforms
from model import AgeEstimator

def evaluate(args):
    device = torch.device(args.device if torch.cuda.is_available() or torch.backends.mps.is_available() else "cpu")
    if args.device == 'mps' and torch.backends.mps.is_available():
        device = torch.device("mps")

    # Load Data
    dataset = UTKFaceDataset(root_dir=args.data_dir, transform=get_transforms('val', args.img_size), num_bins=args.num_bins)
    
    # Use a subset for evaluation if needed, or the whole set. 
    # Ideally we should use the same split as training, but for this script we'll just evaluate on the whole set or a random split.
    # Let's assume we want to evaluate on a hold-out set.
    # For simplicity, we'll just evaluate on the whole folder provided.
    
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # Load Model
    model = AgeEstimator(num_bins=args.num_bins, pretrained=False)
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
    except FileNotFoundError:
        print(f"Error: Model file not found at {args.model_path}")
        return

    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_ages = []
    all_pred_ages = []

    print("Running evaluation...")
    with torch.no_grad():
        for inputs, labels, ages in tqdm(dataloader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_ages.extend(ages.numpy())
            
            # Convert bin to age
            pred_ages = preds.cpu().float() * 10 + 5
            all_pred_ages.extend(pred_ages.numpy())

    # Metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_ages = np.array(all_ages)
    all_pred_ages = np.array(all_pred_ages)

    accuracy = np.mean(all_preds == all_labels)
    mae = np.mean(np.abs(all_pred_ages - all_ages))

    print(f"Accuracy: {accuracy:.4f}")
    print(f"MAE: {mae:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(args.num_bins)))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted Bin')
    plt.ylabel('True Bin')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("Saved confusion_matrix.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/UTKFace", help="Path to dataset")
    parser.add_argument("--model_path", type=str, default="models/best_age_model.pth", help="Path to model checkpoint")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--num_bins", type=int, default=10)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--num_workers", type=int, default=2)
    
    args = parser.parse_args()
    evaluate(args)
