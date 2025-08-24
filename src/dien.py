import torch
import torch.nn as nn
import torch.nn.functional as F

class DIEN(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=16, hidden_dim=16):
        super(DIEN, self).__init__()
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.item_emb = nn.Embedding(num_items, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim + embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, user, history, candidate):
        hist_vec = self.item_emb(history)  # (B, L, D)
        cand_vec = self.item_emb(candidate)  # (B, D)

        output, h = self.gru(hist_vec)  # (B, L, H)
        attn_scores = torch.bmm(output, cand_vec.unsqueeze(-1)).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1).unsqueeze(-1)
        hist_vec = torch.sum(output * attn_weights, dim=1)

        x = torch.cat([hist_vec, cand_vec], dim=-1)
        out = self.fc(x).squeeze(-1)
        return out
