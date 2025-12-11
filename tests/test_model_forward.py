import unittest
import torch
from model import AgeEstimator

class TestModel(unittest.TestCase):
    def test_forward_shape(self):
        backbones = ['mobilenet_v2', 'efficientnet_v2_l', 'vit_l_16']
        num_bins = 101
        batch_size = 2
        dummy_input = torch.randn(batch_size, 3, 224, 224)

        for backbone in backbones:
            print(f"Testing backbone: {backbone}")
            model = AgeEstimator(num_bins=num_bins, pretrained=False, backbone_name=backbone)
            output = model(dummy_input)
            self.assertEqual(output.shape, (batch_size, num_bins))

    def test_predict_age(self):
        model = AgeEstimator(num_bins=101, pretrained=False)
        dummy_input = torch.randn(1, 3, 224, 224)
        
        age = model.predict_age(dummy_input)
        self.assertEqual(age.shape, (1,))

if __name__ == '__main__':
    unittest.main()
