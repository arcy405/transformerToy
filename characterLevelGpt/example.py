import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------
# Dataset (tiny on purpose)
# -----------------------
text = """
hello world
hello deep learning
transformers learn patterns
language models predict text
"""

chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
vocab_size = len(chars)

data = torch.tensor([stoi[c] for c in text])

# -----------------------
# Hyperparameters
# -----------------------
block_size = 32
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
# GPT Model
# -----------------------
class CharGPT(nn.Module):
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

        mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
        x = self.transformer(x, mask)

        return self.lm_head(x)

model = CharGPT()

# -----------------------
# Training
# -----------------------
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

for epoch in range(600):
    logits = model(X)
    loss = F.cross_entropy(
        logits.view(-1, vocab_size),
        Y.view(-1)
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss {loss.item():.4f}")

# -----------------------
# Generation
# -----------------------
def generate(start, max_chars=200, temperature=0.8):
    model.eval()
    context = torch.tensor([stoi[c] for c in start])

    for _ in range(max_chars):
        x = context[-block_size:].unsqueeze(0)

        with torch.no_grad():
            logits = model(x)[0, -1] / temperature
            probs = F.softmax(logits, dim=-1)
            next_char = torch.multinomial(probs, 1).item()

        context = torch.cat([context, torch.tensor([next_char])])

        chars = []
    for i in context:
        chars.append(itos[int(i)])
    return "".join(chars)

# -----------------------
# Test
# -----------------------
print(generate("h"))
print(generate("trans"))
print(generate("t"))
