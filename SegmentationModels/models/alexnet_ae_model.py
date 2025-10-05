import torch.nn as nn
import torch.nn.functional as F
from SegmentationModels.data import config


class AlexNetAE(nn.Module):
    def __init__(self):
        super(AlexNetAE, self).__init__()
        # Architecture with Grayscale (1-channel) input and output
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=2), nn.ReLU(True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2), nn.ReLU(True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1), nn.ReLU(True),
            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1), nn.ReLU(True),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 384, kernel_size=3, stride=2, padding=1, output_padding=0), nn.ReLU(True),
            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1), nn.ReLU(True),
            nn.ConvTranspose2d(256, 256, kernel_size=3, stride=2, padding=1, output_padding=1), nn.ReLU(True),
            nn.ConvTranspose2d(256, 96, kernel_size=3, stride=2, padding=1, output_padding=1), nn.ReLU(True),
            nn.ConvTranspose2d(96, 1, kernel_size=11, stride=4, padding=2, output_padding=2), nn.Tanh()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return F.interpolate(x, size=(config.IMG_SIZE, config.IMG_SIZE), mode='bilinear', align_corners=False)