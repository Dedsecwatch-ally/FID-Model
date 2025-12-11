import os
import glob
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

class UTKFaceDataset(Dataset):
    """
    Dataset class for UTKFace.
    Expected filename format: age_gender_race_date.jpg
    """
    def __init__(self, root_dir, transform=None, num_bins=10):
        """
        Args:
            root_dir (str): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on a sample.
            num_bins (int): Number of age bins for classification.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.num_bins = num_bins
        
        # Get all image files
        self.image_paths = glob.glob(os.path.join(root_dir, "*.jpg"))
        if len(self.image_paths) == 0:
            # Try recursive search or check if dir exists
            self.image_paths = glob.glob(os.path.join(root_dir, "*", "*.jpg"))
            
        if len(self.image_paths) == 0:
            print(f"Warning: No images found in {root_dir}. Make sure to download UTKFace.")

        # Define bins: 0-9, 10-19, ..., 90+
        # We can just use floor(age / 10) and clip at num_bins-1
        
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        filename = os.path.basename(img_path)
        
        try:
            # Parse age from filename: age_gender_race_date.jpg
            age = int(filename.split('_')[0])
        except Exception as e:
            # Fallback or skip
            print(f"Error parsing age from {filename}: {e}")
            age = 25 # Default fallback

        # Load image
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        # Create label
        # Use exact age for 101 classes (0-100)
        bin_label = int(age)
        if bin_label >= self.num_bins:
            bin_label = self.num_bins - 1
        elif bin_label < 0:
            bin_label = 0
            
        return image, bin_label, age
