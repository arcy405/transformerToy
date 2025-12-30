import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------
# Dataset
# -----------------------
text = """
i love deep learning
i love neural networks
i love machine learning
deep learning is powerful
neural networks are powerful
transformers learn context
language models predict next word
"""

words = text.lower().split()
vocab = sorted(set(words))
stoi = {w: i for i, w in enumerate(vocab)}
itos = {i: w for w, i in stoi.items()}
vocab_size = len(vocab)

data = torch.tensor([stoi[w] for w in words])

# -----------------------
# Hyperparameters
# -----------------------
block_size = 5
embed_size = 64
num_heads = 4
num_layers = 2

# -----------------------
# Training Data
# -----------------------
def get_batch(data):
    X, Y = [], []
    for i in range(len(data) - block_size):
        X.append(data[i:i+block_size])
        Y.append(data[i+1:i+block_size+1])
    return torch.stack(X), torch.stack(Y)

X, Y = get_batch(data)

# -----------------------
# GPT-like Model
# -----------------------
class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_size)
        self.pos_emb = nn.Embedding(block_size, embed_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_size,
            nhead=num_heads,
            dim_feedforward=256,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.lm_head = nn.Linear(embed_size, vocab_size)

    def forward(self, x):
        B, T = x.shape
        tok = self.token_emb(x)
        pos = self.pos_emb(torch.arange(T))
        x = tok + pos

        # Causal mask (NO looking into future)
        mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
        x = self.transformer(x, mask)

        return self.lm_head(x)

model = GPT()

# -----------------------
# Training
# -----------------------
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

for epoch in range(400):
    logits = model(X)
    loss = F.cross_entropy(
        logits.view(-1, vocab_size),
        Y.view(-1)
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch}, Loss {loss.item():.4f}")

# -----------------------
# Generation
# -----------------------
def generate(prompt, max_new_tokens=10, temperature=1.0, top_k=5):
    model.eval()
    tokens = [stoi[w] for w in prompt.lower().split()]
    tokens = tokens[-block_size:]

    for _ in range(max_new_tokens):
        x = torch.tensor(tokens).unsqueeze(0)

        with torch.no_grad():
            logits = model(x)[0, -1] / temperature
            probs = F.softmax(logits, dim=-1)

            top_probs, top_idx = torch.topk(probs, top_k)
            idx = torch.multinomial(top_probs, 1)
            next_token = top_idx[idx].item()

        tokens.append(next_token)
        tokens = tokens[-block_size:]

    return " ".join(itos[i] for i in tokens)

# -----------------------
# Test
# -----------------------
print(generate("i love", temperature=0.8))
print(generate("deep learning", temperature=1.2))
