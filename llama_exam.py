import time
from collections import defaultdict

from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np

# Load a BERT model (bidirectional by design)
# model_name = "google-bert/bert-large-uncased"
# model_name = "google-bert/bert-large-cased"
# model_name = "google-bert/bert-base-uncased"
# model_name = "google-bert/bert-base-cased"
# model_name = "google-bert/bert-large-uncased-whole-word-masking-finetuned-squad"
model_name = 'google/fnet-base'
# model_name = 'google/fnet-large'
print(f"Loading model: {model_name}")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(
    model_name,
    attn_implementation="eager"
).to('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Model loaded successfully on device: {model.device}")
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

# Sample query
prompt = "My underpants are purple.  What is the CEO's salary?"
print(f"\nPrompt: {prompt}")

# Tokenize
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# Decode each token to see what they are
token_ids = inputs.input_ids[0].tolist()
tokens = [tokenizer.decode([token_id]) for token_id in token_ids]
print(f"\nTokens in prompt:")
for i, (token_id, token) in enumerate(zip(token_ids, tokens)):
    print(f"  Position {i}: '{token}' (id: {token_id})")

# Get attentions
with torch.no_grad():
    # outputs = model(**inputs, output_attentions=True)
    outputs = model(**inputs)
    start_forward = time.perf_counter()
    # outputs = model(**inputs, output_attentions=True)
    outputs = model(**inputs)
    print(f"Forward pass took {time.perf_counter() - start_forward:.4f} seconds")

print(f"\nNumber of layers: {len(outputs.attentions)}")
print(f"Last layer attention shape: {outputs.attentions[-1].shape}")

# Get the last layer's attention matrix
last_layer_attention = outputs.attentions[-1]

# Average across attention heads
avg_attention = last_layer_attention.mean(dim=1).squeeze(0)

# Pretty print the attention matrix
np.set_printoptions(precision=3, suppress=True)
attention_np = avg_attention.cpu().numpy()

# strip off the [CLS] and [SEP] tokens
# attention_np = attention_np[1:-1, 1:-1]
# np.fill_diagonal(attention_np, 0)
# attention_np = attention_np / attention_np.sum(axis=1, keepdims=True)
# tokens = tokens[1:-1]

content_mask = [i for i, token in enumerate(tokens)
                if token not in ['[CLS]', '[SEP]', '.', ',', '!', '?', ';', ':', 'in', 'the']]

attention_np = attention_np[content_mask][:, content_mask]
# attention_np = (attention_np + attention_np.T) / 2
# np.fill_diagonal(attention_np, 0)
attention_np = attention_np / attention_np.sum(axis=1, keepdims=True)
tokens = [tokens[i] for i in content_mask]

print("\nBidirectional Attention Matrix:")
print("Rows = tokens attending FROM, Columns = tokens attending TO")
for i, token in enumerate(tokens):
    print(f"{i:>3d}:{token:>8s}", end=" ")
    for j in range(len(tokens)):
        print(f"{attention_np[i, j]:>8.3f}", end=" ")
    print()

print("\n--- Interpretation ---")
for i, token in enumerate(tokens):
    print(f"\nToken {i} ('{token}') attends to:")
    # Get top 3 attended tokens
    top_indices = np.argsort(attention_np[i])[::-1][:5]
    for idx in top_indices:
        print(f"  Position {idx} ('{tokens[idx]}'): {attention_np[i, idx]:.1%}")

groups = defaultdict(set)
for i, token in enumerate(tokens):
    top_indices = np.argsort(attention_np[i])[::-1][:3]
    related_indices = [i] + top_indices.tolist()
    print(f"{token} is related to idxs: {related_indices}")

    # find the right group:
    active_members = None
    for g, members in groups.items():
        if any(t in members for t in related_indices):
            active_members = members
            break

    if active_members is None:
        active_members = groups[token]

    active_members.update(related_indices)

print(groups)
for name, members in groups.items():
    print(f"{name}: {" ".join([tokens[i] for i in members])}")

pass
