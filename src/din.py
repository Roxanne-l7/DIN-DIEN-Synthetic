import torch
import torch.nn as nn
import torch.nn.functional as F

class DIN(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=16):
        super(DIN, self).__init__()
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.item_emb = nn.Embedding(num_items, embed_dim)

        self.fc = nn.Sequential(
            nn.Linear(embed_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, user, history, candidate):
        hist_vec = self.item_emb(history)  # (B, L, D)
        cand_vec = self.item_emb(candidate)  # (B, D)

        attn_scores = torch.bmm(hist_vec, cand_vec.unsqueeze(-1)).squeeze(-1)  # (B, L)
        attn_weights = F.softmax(attn_scores, dim=1).unsqueeze(-1)  # (B, L, 1)
        hist_vec = torch.sum(hist_vec * attn_weights, dim=1)  # (B, D)

        x = torch.cat([hist_vec, cand_vec], dim=-1)
        out = self.fc(x).squeeze(-1)
        return out
