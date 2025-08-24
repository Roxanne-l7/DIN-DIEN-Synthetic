import numpy as np
import torch
from torch.utils.data import Dataset

NUM_USERS = 1000
NUM_ITEMS = 500
SEQ_LEN = 10
DATA_SIZE = 5000

def generate_synthetic_data(n_samples=DATA_SIZE):
    users, histories, candidates, labels = [], [], [], []
    for _ in range(n_samples):
        user = np.random.randint(0, NUM_USERS)
        history = np.random.randint(0, NUM_ITEMS, size=SEQ_LEN)
        candidate = np.random.randint(0, NUM_ITEMS)
        label = 1 if candidate in history and np.random.rand() > 0.3 else 0
        users.append(user)
        histories.append(history)
        candidates.append(candidate)
        labels.append(label)
    return np.array(users), np.array(histories), np.array(candidates), np.array(labels)

class RecDataset(Dataset):
    def __init__(self, users, histories, candidates, labels):
        self.users = users
        self.histories = histories
        self.candidates = candidates
        self.labels = labels

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return {
            "user": torch.tensor(self.users[idx], dtype=torch.long),
            "history": torch.tensor(self.histories[idx], dtype=torch.long),
            "candidate": torch.tensor(self.candidates[idx], dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.float)
        }
