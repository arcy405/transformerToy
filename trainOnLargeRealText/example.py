import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================
# Load Dataset
# =========================
with open("/Users/archana/AIProjects/transformer/trainOnLargeRealText/data.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
vocab_size = len(chars)

data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

print("Vocab size:", vocab_size)
print("Total characters:", len(data))

# =========================
# Hyperparameters
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"

block_size = 128
embed_size = 128
num_heads = 4
num_layers = 4
batch_size = 64
learning_rate = 3e-4
max_steps = 5000

# =========================
# Batch Sampling
# =========================
def get_batch(data):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    X = torch.stack([data[i:i+block_size] for i in ix])
    Y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return X.to(device), Y.to(device)

# =========================
# GPT Model
# =========================
class CharGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_size)
        self.pos_emb = nn.Embedding(block_size, embed_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_size,
            nhead=num_heads,
            dim_feedforward=4 * embed_size,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.lm_head = nn.Linear(embed_size, vocab_size)

    def forward(self, x):
        B, T = x.shape
        tok = self.token_emb(x)
        pos = self.pos_emb(torch.arange(T, device=x.device))
        x = tok + pos

        # causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        x = self.transformer(x, mask)

        return self.lm_head(x)

model = CharGPT().to(device)

# =========================
# Training
# =========================
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for step in range(max_steps):
    X, Y = get_batch(data)

    logits = model(X)
    loss = F.cross_entropy(
        logits.view(-1, vocab_size),
        Y.view(-1)
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 500 == 0:
        print(f"Step {step}, Loss: {loss.item():.4f}")

# =========================
# Text Generation
# =========================
@torch.no_grad()
def generate(start_text, max_chars=500, temperature=0.8):
    model.eval()
    context = torch.tensor(
        [stoi[c] for c in start_text],
        dtype=torch.long,
        device=device
    )

    for _ in range(max_chars):
        x = context[-block_size:].unsqueeze(0)
        logits = model(x)[0, -1] / temperature
        probs = F.softmax(logits, dim=-1)
        next_char = torch.multinomial(probs, 1).item()
        context = torch.cat([context, torch.tensor([next_char], device=device)])

    return "".join(itos[int(i)] for i in context)

# =========================
# Test Generation
# =========================
print("\n--- GENERATED TEXT ---\n")
print(generate("CHAPTER", max_chars=600, temperature=0.7))
