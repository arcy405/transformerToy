import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ----------------------------
# Small Dataset
# ----------------------------
text = """
i love deep learning
i love neural networks
i love machine learning
deep learning is powerful
neural networks are powerful
"""

# ----------------------------
# Tokenization (word-level)
# ----------------------------
words = text.lower().split()
vocab = sorted(set(words))
stoi = {w: i for i, w in enumerate(vocab)}
itos = {i: w for w, i in stoi.items()}
vocab_size = len(vocab)

# Encode full text
data = torch.tensor([stoi[w] for w in words])

# ----------------------------
# Create training pairs
# ----------------------------
def get_batch(data, block_size=3):
    x, y = [], []
    for i in range(len(data) - block_size):
        x.append(data[i:i+block_size])
        y.append(data[i+block_size])
    return torch.stack(x), torch.tensor(y)

block_size = 3
X, Y = get_batch(data, block_size)

# ----------------------------
# Transformer Model
# ----------------------------
class NextWordModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 32)
        self.pos_embed = nn.Embedding(block_size, 32)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=128,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(32, vocab_size)

    def forward(self, x):
        B, T = x.shape
        token_emb = self.embed(x)
        pos = torch.arange(T)
        pos_emb = self.pos_embed(pos)
        x = token_emb + pos_emb
        x = self.transformer(x)
        x = x[:, -1, :]  # last token
        return self.fc(x)

model = NextWordModel()

# ----------------------------
# Training
# ----------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(300):
    logits = model(X)
    loss = F.cross_entropy(logits, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# ----------------------------
# Prediction Function
# ----------------------------
def predict_next(sentence, top_k=5):
    model.eval()
    tokens = sentence.lower().split()[-block_size:]
    tokens = [stoi[w] for w in tokens]
    x = torch.tensor(tokens).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=-1).squeeze()

    top_probs, top_idx = torch.topk(probs, top_k)

    print("\nNext word predictions:")
    for p, i in zip(top_probs, top_idx):
        bar = "█" * int(p.item() * 40)
        print(f"{itos[i.item()]:<12} {p.item():.2f} {bar}")

# ----------------------------
# Test
# ----------------------------
predict_next("i love neural")
