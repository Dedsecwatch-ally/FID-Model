import unittest
import os
import torch
from PIL import Image
from utils.dataloaders import UTKFaceDataset
from utils.transforms import get_transforms

class TestDataloader(unittest.TestCase):
    def setUp(self):
        # Create a dummy dataset directory
        self.test_dir = "tests/dummy_data"
        os.makedirs(self.test_dir, exist_ok=True)
        
        # Create dummy images
        # Format: age_gender_race_date.jpg
        self.filenames = [
            "25_1_0_20170104.jpg",
            "30_0_1_20170104.jpg",
            "100_1_2_20170104.jpg" # Age 100 -> Bin 9 (if 10 bins)
        ]
        
        for fname in self.filenames:
            img = Image.new('RGB', (100, 100), color='red')
            img.save(os.path.join(self.test_dir, fname))

    def tearDown(self):
        # Cleanup
        for fname in self.filenames:
            os.remove(os.path.join(self.test_dir, fname))
        os.rmdir(self.test_dir)

    def test_dataset_len(self):
        dataset = UTKFaceDataset(self.test_dir, num_bins=10)
        self.assertEqual(len(dataset), 3)

    def test_getitem(self):
        dataset = UTKFaceDataset(self.test_dir, transform=get_transforms('val', 224), num_bins=10)
        img, label, age = dataset[0]
        
        self.assertEqual(img.shape, (3, 224, 224))
        self.assertIsInstance(label, int)
        self.assertIsInstance(age, int)
        
        # Check specific label
        # 25 -> bin 2
        self.assertEqual(dataset[0][1], 2)
        self.assertEqual(dataset[0][2], 25)
        
        # Check max bin
        # 100 -> bin 9 (max index for 10 bins)
        self.assertEqual(dataset[2][1], 9)

if __name__ == '__main__':
    unittest.main()
