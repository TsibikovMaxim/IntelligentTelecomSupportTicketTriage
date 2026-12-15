import re

import torch
from torch import nn


def words(text):
    return re.findall(r"[a-z]+|\d+", text.lower())[:64]


def encode(texts, vocab):
    ids = torch.zeros(len(texts), 65, dtype=torch.long)
    ids[:, 0] = 2
    for i, text in enumerate(texts):
        tokens = [vocab.get(w, 1) for w in words(text)]
        ids[i, 1:1+len(tokens)] = torch.tensor(tokens, dtype=torch.long)
    return ids


class Encoder(nn.Module):
    def __init__(self, size, classes):
        super().__init__()
        self.embedding = nn.Embedding(size, 64, padding_idx=0)
        self.position = nn.Embedding(65, 64)
        self.layer = nn.TransformerEncoderLayer(64, 4, 128, batch_first=True)
        self.head = nn.Linear(64, classes)

    def forward(self, tokens):
        values = self.embedding(tokens) + self.position(torch.arange(tokens.size(1)))
        features = self.layer(values, src_key_padding_mask=tokens.eq(0))
        return self.head(features[:, 0])

