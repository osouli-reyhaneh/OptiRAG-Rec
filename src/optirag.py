import torch
import torch.nn as nn

class MultiHeadEarlyExitPredictor(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        # Shallow / Early Exit Head
        self.head1 = nn.Linear(in_dim, 1)
        # Deep Intermediate Transform
        self.mid = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        # Deep / Final Exit Head
        self.head2 = nn.Linear(in_dim, 1)

    def forward(self, x):
        logit1 = self.head1(x)
        h = self.mid(x)
        logit2 = self.head2(h)
        return logit1.squeeze(-1), logit2.squeeze(-1)

class OptiRAGRec(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(num_users + 1, embed_dim)
        self.item_emb = nn.Embedding(num_items + 1, embed_dim)
        
        # RAG / Contextual Feature Projector
        self.rag_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh()
        )
        self.predictor = MultiHeadEarlyExitPredictor(embed_dim * 2)

    def forward(self, u, i):
        u_e = self.user_emb(u)
        i_e = self.item_emb(i)
        i_rag = self.rag_proj(i_e)
        i_final = 0.5 * (i_e + i_rag)
        
        feat = torch.cat([u_e, i_final], dim=-1)
        return self.predictor(feat)
