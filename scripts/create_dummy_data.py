import os
import numpy as np
from PIL import Image
import random

def create_dummy_data(root_dir="data/UTKFace", num_samples=50):
    os.makedirs(root_dir, exist_ok=True)
    print(f"Creating {num_samples} dummy images in {root_dir}...")
    
    for i in range(num_samples):
        # Random age between 1 and 100
        age = random.randint(1, 100)
        gender = random.randint(0, 1)
        race = random.randint(0, 4)
        date = "20170104"
        
        filename = f"{age}_{gender}_{race}_{date}_{i}.jpg"
        path = os.path.join(root_dir, filename)
        
        # Create random image
        img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        Image.fromarray(img).save(path)
        
    print("Dummy data created.")

if __name__ == "__main__":
    create_dummy_data()
