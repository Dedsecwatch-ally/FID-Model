import torch
import torch.nn as nn
from torchvision import models

class AgeEstimator(nn.Module):
    def __init__(self, num_bins=101, pretrained=True, backbone_name='mobilenet_v2'):
        super(AgeEstimator, self).__init__()
        
        self.backbone_name = backbone_name
        self.num_bins = num_bins
        
        # Load Backbone
        if backbone_name == 'mobilenet_v2':
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v2(weights=weights)
            in_features = self.backbone.classifier[1].in_features
            # Replace classifier
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=0.2),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(p=0.2),
                nn.Linear(512, num_bins)
            )
            
        elif backbone_name == 'efficientnet_v2_l':
            weights = models.EfficientNet_V2_L_Weights.DEFAULT if pretrained else None
            self.backbone = models.efficientnet_v2_l(weights=weights)
            in_features = self.backbone.classifier[1].in_features
            # EfficientNet Classifier:
            # (classifier): Sequential(
            #   (0): Dropout(p=0.4, inplace=True)
            #   (1): Linear(in_features=1280, out_features=1000, bias=True)
            # )
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=0.4),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(p=0.2),
                nn.Linear(512, num_bins)
            )
            
        elif backbone_name == 'vit_l_16':
            weights = models.ViT_L_16_Weights.DEFAULT if pretrained else None
            self.backbone = models.vit_l_16(weights=weights)
            in_features = self.backbone.heads.head.in_features
            # ViT Classifier:
            # (heads): Sequential(
            #   (head): Linear(in_features=768, out_features=1000, bias=True)
            # )
            self.backbone.heads.head = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(p=0.1),
                nn.Linear(512, num_bins)
            )
            
        else:
            raise ValueError(f"Unknown backbone: {backbone_name}")

        # Create a buffer for indices: [0, 1, 2, ..., num_bins-1]
        self.register_buffer('indices', torch.arange(num_bins).float())

    def forward(self, x):
        return self.backbone(x)

    def predict_age(self, x):
        """
        Returns estimated age (scalar) using Expectation Regression (DEX).
        Expected Age = sum(P_i * i)
        """
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        
        # Expectation: sum(prob * index)
        # probs: (B, num_bins), indices: (num_bins)
        # Result: (B,)
        pred_age = torch.sum(probs * self.indices, dim=1)
        
        return pred_age
