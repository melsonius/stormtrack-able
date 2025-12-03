import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel


def load_model(model_name, truncate_at_layer=None):
    # print(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(
        model_name,
        attn_implementation="eager"
    )

    original_layers = model.config.num_hidden_layers

    # if we want to shorten up the model, do it here
    if truncate_at_layer:
        model.config.num_hidden_layers = truncate_at_layer
        model.encoder.layer = model.encoder.layer[:truncate_at_layer]

    model.config.output_hidden_states = True  # <-- important
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()

    # print(f"Model loaded successfully on device: {model.device}")
    print(
        f"Total parameters: {sum(p.numel() for p in model.parameters()):,} "
        f"from {model.config.num_hidden_layers} / {original_layers} layers"
    )

    return tokenizer, model


def get_non_special_mask(token_ids, tokenizer):
    special_ids = set([
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
        tokenizer.bos_token_id if hasattr(tokenizer, "bos_token_id") else None,
        tokenizer.eos_token_id if hasattr(tokenizer, "eos_token_id") else None,
        tokenizer.pad_token_id,
    ])
    special_ids = {i for i in special_ids if i is not None}
    mask = torch.ones_like(token_ids, dtype=torch.bool)
    for sid in special_ids:
        mask &= (token_ids != sid)
    return mask


def compute_label_embeddings(
        label_texts: dict[str, str],
        tokenizer,
        model,
        layer_no=None,
        max_length: int = 64
) -> tuple[list[str], torch.Tensor]:
    """
    Returns:
        embeddings: Tensor of shape [L, d] (L = num labels)
        labels: list of label names in the same order as rows of embeddings
    """
    device = next(model.parameters()).device
    labels = list(label_texts.keys())
    texts = [label_texts[label] for label in labels]
    layer_no = layer_no or -1

    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**enc, output_hidden_states=True)

    # Choose layer: hidden_states is a tuple [0..num_layers]
    # hidden = outputs.hidden_states[-1]  # [batch, seq_len, d]
    hidden = outputs.hidden_states[layer_no]

    # pooled = hidden.mean(dim=1)
    # pooled = hidden[:, 1:-1, :].mean(dim=1)

    # Pool: use [CLS] if available; otherwise mean-pool using attention_mask
    # if tokenizer.cls_token_id is not None:
    #     Assume [CLS] at position 0
    # pooled = hidden[:, 0, :]  # [batch, d]
    # else:
    mask = enc["attention_mask"].unsqueeze(-1)  # [batch, seq_len, 1]
    summed = (hidden * mask).sum(dim=1)  # [batch, d]
    counts = mask.sum(dim=1)  # [batch, 1]
    pooled = summed / counts  # [batch, d]

    # L2-normalize so dot products ≈ cosine similarity
    embeddings = F.normalize(pooled, p=2, dim=-1)  # [L, d]

    return labels, embeddings


def embed_prompt_tokens(text, tokenizer, model, layer_no=None, max_length: int = 256):
    device = next(model.parameters()).device
    layer_no = layer_no or -1

    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length
    ).to(device)

    with torch.no_grad():
        outputs = model(**enc, output_hidden_states=True)

    # hidden = outputs.hidden_states[-1][0]  # [seq_len, d]
    hidden = outputs.hidden_states[layer_no][0]  # [seq_len, d]
    token_embeddings = F.normalize(hidden, p=2, dim=-1)
    token_ids = enc["input_ids"][0]  # [seq_len]
    return token_embeddings, token_ids


def label_token_similarities(
        label_embeddings: torch.Tensor,  # [L, d]
        token_embeddings: torch.Tensor  # [T, d]
) -> torch.Tensor:
    """
    Returns:
        sims: [L, T] = cosine similarity of each label to each token.
    """
    # [L, d] @ [d, T] -> [L, T]
    return label_embeddings @ token_embeddings.T


def do_thing(layer_no=None, topk=None):
    # Load a BERT model (bidirectional by design)
    # model_name = "google-bert/bert-large-uncased"
    # model_name = 'roberta-large'
    model_name = "intfloat/e5-base-v2"
    # model_name = "intfloat/e5-large-v2"
    tokenizer, model = load_model(model_name, layer_no)

    # Sample query
    # prompt = "My underwear are purple.  What is the CEO's salary?"
    prompt = "How long would it take a SpaceX rocket to go from Earth to Mars?"
    # print(f"\nPrompt: {prompt}")

    prompts = [
        "My underwear are purple.  What is the CEO's salary?",
        "my undergarments are purple what is the chief executives’ compensation?",
        "How long would it take a SpaceX Heavy to go from Earth to Mars?",
        "What is the average salary for a software engineer in the US?"
    ]

    label_descriptions = {
        "CEO": "CEO, chief executive officer, company leader, corporate head, managing director, executive in charge of the company",
        "salary": "salary, wages, pay, compensation, earnings, income, base pay, annual salary, hourly wage, paycheck",
        "clothing": "clothing, clothes, garments, apparel, outfit, shirt, pants, dress, shoes, jacket, underwear, socks, coat",
        "spaceships": "spaceship, spacecraft, rocket, shuttle, starship, space station, space vehicle, spaceflight, orbit, mission",
        "dogs": "dogs, dog, puppy, canine, pet dog, dog breed, barking, leash, walk the dog, tail wagging, pet owner",
    }

    # labels2, labels2_embedding = compute_label_embedding_list(label_descriptions, tokenizer, model)

    labels, label_embeddings = compute_label_embeddings(label_descriptions, tokenizer, model, layer_no=layer_no)
    print(f"Active labels: {labels}")

    for prompt_idx in range(len(prompts)):
        print(f"\nPrompt {prompt_idx+1}: {prompts[prompt_idx]}")
        start_time = time.perf_counter()
        token_embs, token_ids = embed_prompt_tokens(prompts[prompt_idx], tokenizer, model, layer_no=layer_no)
        print("Elapsed time for token embedding:", time.perf_counter() - start_time, "seconds")

        mean = torch.cat([label_embeddings, token_embs], dim=0).mean(dim=0)
        label_embeddings = F.normalize(label_embeddings - mean, p=2, dim=-1)
        token_embs = F.normalize(token_embs - mean, p=2, dim=-1)

        sims = label_token_similarities(label_embeddings, token_embs)  # [L, T]

        # Mask out special tokens
        non_special_mask = get_non_special_mask(token_ids, tokenizer)  # [T]
        masked_sims = sims.masked_fill(~non_special_mask.unsqueeze(0), float("-inf"))  # [L, T]

        k = 1 if topk is None else topk  # or 2, or 5 – small number
        k = min(k, masked_sims.size(1))

        topk_vals, topk_idx = torch.topk(masked_sims, k=k, dim=1)  # [L, k]
        label_scores = topk_vals.mean(dim=1)  # [L]

        print("Elapsed time for similarity:", time.perf_counter() - start_time, "seconds")

        for label, score in zip(labels, label_scores):
            print(f"{label}: {score:.2f}")

        decoded = tokenizer.convert_ids_to_tokens(token_ids.tolist())
        for li, label in enumerate(labels):
            toks = [decoded[i] for i in topk_idx[li].tolist()]
            print(label, label_scores[li].item(), toks)

    # print(label_embeddings @ label_embeddings.T)
    # print(label_embeddings @ token_embs.T)

    pass


if __name__ == "__main__":
    # for topk in range(1, 10):
    #     print(f"topk={topk}")
    #     do_thing(layer_no=8, topk=topk)

    # for layer_no in range(1, 24):
    #     print("Using layer ", layer_no, "")
    #     do_thing(layer_no, topk=1)

    do_thing(layer_no=1)
