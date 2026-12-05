import json
from pathlib import Path
import streamlit as st
import torch
import torch.nn as nn
from torch.nn import functional as F

st.set_page_config(page_title="Shakespeare GPT Studio", page_icon="🎭", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "shakespeare_gpt_1.pth"
VOCAB_PATH = BASE_DIR / "vocab_config.json"

# Match the architecture hyperparameters used during training
BLOCK_SIZE = 258
N_EMBD = 384
N_HEAD = 6
N_LAYER = 6
DROPOUT = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Head(nn.Module):
    def __init__(self, head_size: int):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedFoward(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block(N_EMBD, n_head=N_HEAD) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        _, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=DEVICE))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T_out, C = logits.shape
            logits = logits.view(B * T_out, C)
            targets = targets.view(B * T_out)
            loss = F.cross_entropy(logits, targets)
        return logits, loss


@st.cache_resource
def load_model_and_vocab(weights_file: str, vocab_file: str):
    with open(vocab_file, "r", encoding="utf-8") as f:
        vocab_config = json.load(f)

    chars = vocab_config["chars"]
    vocab_size = int(vocab_config["vocab_size"])
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    model = GPTLanguageModel(vocab_size=vocab_size).to(DEVICE)
    state_dict = torch.load(weights_file, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    return model, stoi, itos


def generate_text(
    model: GPTLanguageModel,
    stoi: dict[str, int],
    itos: dict[int, str],
    prompt_text: str,
    max_new_tokens: int = 250,
    temperature: float = 0.8,
) -> tuple[str, list[str]]:
    skipped_chars = sorted({ch for ch in prompt_text if ch not in stoi})
    clean_prompt = "".join(ch for ch in prompt_text if ch in stoi)

    if clean_prompt:
        encoded = [stoi[c] for c in clean_prompt]
        context = torch.tensor([encoded], dtype=torch.long, device=DEVICE)
        generated_ids = list(encoded)
    else:
        context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
        generated_ids = [0]

    safe_temp = max(temperature, 1e-5)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = context[:, -BLOCK_SIZE:]
            logits, _ = model(idx_cond)
            next_logits = logits[:, -1, :] / safe_temp
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            context = torch.cat((context, next_token), dim=1)
            generated_ids.append(next_token.item())

    return "".join(itos[i] for i in generated_ids), skipped_chars


st.title("🎭 Shakespeare GPT")
st.caption(f"Character-level decoder-only Transformer running on `{DEVICE.upper()}`")

if not WEIGHTS_PATH.exists() or not VOCAB_PATH.exists():
    st.error(
        "Missing `shakespeare_gpt_1.pth` or `vocab_config.json` in the app folder. "
        "Place both downloaded files next to `app.py`."
    )
    st.stop()

model, stoi, itos = load_model_and_vocab(str(WEIGHTS_PATH), str(VOCAB_PATH))

with st.sidebar:
    st.header("Generation Settings")
    max_new_tokens = st.slider("Max new characters", min_value=50, max_value=800, value=250, step=25)
    temperature = st.slider("Temperature", min_value=0.2, max_value=1.5, value=0.8, step=0.05)
    st.divider()
    st.caption(f"Vocabulary size: {len(stoi)} characters")
    st.caption(f"Context window: {BLOCK_SIZE} tokens")

prompt = st.text_area(
    "Starting prompt",
    value="ROMEO:\n",
    height=120,
    help="Enter starting text. Any character not in the training vocabulary will be skipped safely.",
)

if st.button("Generate", type="primary"):
    with st.spinner("Generating lines..."):
        output_text, skipped = generate_text(
            model=model,
            stoi=stoi,
            itos=itos,
            prompt_text=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    if skipped:
        st.warning(f"Ignored characters outside vocabulary: {''.join(skipped)}")

    st.subheader("Generated Output")
    st.code(output_text, language=None)
    st.download_button(
        label="Download Output (.txt)",
        data=output_text,
        file_name="shakespeare_output.txt",
        mime="text/plain",
    )