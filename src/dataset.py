import torch
from torch.utils.data import Dataset

class FMADataset(Dataset):
    def __init__(self, features, labels, device="cpu"):
        """
        Store data attributes, file paths, or references here.
        """
        self.features = features
        self.labels = labels
        self.device = device

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = self.features[idx]
        y = self.labels[idx]
        
        # Convert to PyTorch Tensors if they aren't already
        x = torch.tensor(x, dtype=torch.float32, device=self.device)
        y = torch.tensor(y, dtype=torch.long, device=self.device)

        return x, y
