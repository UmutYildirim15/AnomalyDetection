from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.v2 as transforms
import config


class MVTecDataset(Dataset):
    def __init__(self, root_dir, phase='train', model_type='ae'):
        self.root_dir = Path(root_dir)
        self.phase = phase
        self.model_type = model_type

        # Set transformations and parameters based on the model type
        if self.model_type == 'alexnet_ae':
            self.image_size = (config.IMG_SIZE, config.IMG_SIZE)
            # Grayscale transformations for AlexNetAE
            self.transform = transforms.Compose([
                transforms.ToImage(),
                transforms.ToDtype(torch.float32, scale=True),
                transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
                transforms.Grayscale(num_output_channels=1),
                transforms.Normalize(mean=(0.5,), std=(0.5,))  ## Necessary normalization since we have 1 channels instead of 3 channles RGB.
            ])
            self.original_image_transform = transforms.Compose([
                transforms.ToImage(),
                transforms.ToDtype(torch.float32, scale=True),
                transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
                transforms.Grayscale(num_output_channels=1),
            ])
        else:  # Default RGB transformations for 'ae' and 'vae'
            self.image_size = (config.IMG_SIZE, config.IMG_SIZE)
            self.train_transform = transforms.Compose([
                transforms.ToImage(),
                transforms.ToDtype(torch.float32, scale=True),
                transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            self.test_transform = transforms.Compose([
                transforms.ToImage(),
                transforms.ToDtype(torch.float32, scale=True),
                transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            self.original_image_transform = transforms.Compose([
                transforms.ToImage(),
                transforms.ToDtype(torch.float32, scale=True),
                transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
            ])

        self.mask_transform = transforms.Compose([
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.NEAREST, antialias=True),
        ])

        self.image_paths, self.labels, self.mask_paths = self.load_paths()

    def load_paths(self):
        image_paths, labels, mask_paths = [], [], []
        data_path = self.root_dir / self.phase
        if self.phase == 'train':
            good_dir = data_path / 'good'
            paths = sorted(list(good_dir.glob('*.png')))
            image_paths.extend(paths)
            labels.extend([0] * len(paths))
            mask_paths.extend([None] * len(paths))
        else:
            defect_types = [d.name for d in data_path.iterdir() if d.is_dir()]
            for defect_type in defect_types:
                defect_dir = data_path / defect_type
                paths = sorted(list(defect_dir.glob('*.png')))
                image_paths.extend(paths)
                if defect_type == 'good':
                    labels.extend([0] * len(paths))
                    mask_paths.extend([None] * len(paths))
                else:
                    labels.extend([1] * len(paths))
                    ground_truth_dir = self.root_dir / 'ground_truth' / defect_type
                    mask_paths.extend(sorted(list(ground_truth_dir.glob('*.png'))))
        return image_paths, labels, mask_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")

        if self.model_type == 'alexnet_ae':
            normalized_image_tensor = self.transform(image)
            original_image_tensor = self.original_image_transform(image)
            # Return a dummy mask since this model doesn't use one
            mask_tensor = torch.zeros((1, *self.image_size), dtype=torch.float32)
        else:  # for 'ae' and 'vae'
            if self.phase == 'train':
                normalized_image_tensor = self.train_transform(image)
            else:
                normalized_image_tensor = self.test_transform(image)

            original_image_tensor = self.original_image_transform(image)
            if self.mask_paths[idx] and Path(self.mask_paths[idx]).exists():
                mask = Image.open(self.mask_paths[idx]).convert("L")
                mask_tensor = self.mask_transform(mask)
            else:
                mask_tensor = torch.zeros((1, *self.image_size), dtype=torch.float32)

        label = self.labels[idx]
        return normalized_image_tensor, mask_tensor, label, original_image_tensor