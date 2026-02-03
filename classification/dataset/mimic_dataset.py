
"""
MIMIC-CXR-JPG Dataset Loader for InternImage
Place this file in: classification/dataset/mimic_dataset.py
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image


class MIMICCXRDataset(Dataset):
    """MIMIC-CXR-JPG Dataset for multi-label chest X-ray classification"""
    
    def __init__(self, 
                 csv_file,
                 data_root,
                 transform=None,
                 label_cols=None):
        """
        Args:
            csv_file: Path to CSV with labels (e.g., 'data/mimic-processed/train_labels.csv')
            data_root: Root directory of MIMIC images (e.g., '/scratch/dpraja12/data/mimic')
            transform: Image transformations
            label_cols: List of label column names
        """
        print(f"Loading MIMIC dataset from {csv_file}")
        self.df = pd.read_csv(csv_file)
        self.data_root = data_root
        self.transform = transform
        
        if label_cols is None:
            self.label_cols = [
                'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
                'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
                'Lung Opacity', 'No Finding', 'Pleural Effusion',
                'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
            ]
        else:
            self.label_cols = label_cols
        
        # Verify label columns exist
        missing_cols = [col for col in self.label_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing label columns: {missing_cols}")
        
        # Drop rows with NaN in any label column
        initial_len = len(self.df)
        self.df = self.df.dropna(subset=self.label_cols)
        if len(self.df) < initial_len:
            print(f"Dropped {initial_len - len(self.df)} rows with NaN labels")
        
        print(f"Loaded {len(self.df)} samples with {len(self.label_cols)} labels")
        
        # Print label distribution
        for col in self.label_cols:
            pos_count = (self.df[col] == 1.0).sum()
            print(f"  {col}: {pos_count} positive ({100*pos_count/len(self.df):.1f}%)")
        
        # Add this property
        self._num_classes = len(self.label_cols)
    
    @property
    def num_classes(self):
        return self._num_classes
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Build image path - handle both with and without 'files' prefix
        img_rel_path = row['image_path']
        
        # Try with 'files' prefix first (standard MIMIC structure)
        img_path = os.path.join(self.data_root, 'files', img_rel_path)
        if not os.path.exists(img_path):
            # Try without 'files' prefix
            img_path = os.path.join(self.data_root, img_rel_path)
        
        try:
            # MIMIC images are grayscale, convert to RGB for pretrained models
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a blank image if there's an error
            image = Image.new('RGB', (224, 224), color='black')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Get labels (convert to float tensor for multi-label)
        # Fill NaN with 0.0 (uncertain labels treated as negative)
        labels = torch.tensor(
            [float(row[col]) if pd.notna(row[col]) else 0.0 for col in self.label_cols],
            dtype=torch.float32
        )
        
        return image, labels

# Add this function at the end of the file
def build_mimic_dataset(config, is_train=True):
    """Build MIMIC dataset with config"""
    import torchvision.transforms as transforms

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    if is_train:
        transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        csv_file = os.path.join(config.DATA.DATA_PATH, 'mimic-processed/train_labels.csv')
    else:
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        csv_file = os.path.join(config.DATA.DATA_PATH, 'mimic-processed/validate_labels.csv')

    dataset = MIMICCXRDataset(
        csv_file=csv_file,
        data_root=config.DATA.DATA_PATH,
        transform=transform
    )
    
    return dataset