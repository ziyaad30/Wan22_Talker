import gc
import html
import os
import re
import ftfy
import llama_cpp
import numpy as np
import torch
import torch.nn.functional as F
import contextlib
from diffusers.utils import is_ftfy_available  # Todo: try no using this


MODEL_PATH = r"C:\Users\User\PycharmProjects\pythonProject\models\clip\umt5-xxl-encode-only-Q4_K_M.gguf"


def basic_clean(text):
    text = text.encode('ascii', 'ignore').decode('ascii')  # Add this line
    if is_ftfy_available():
        text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def prompt_clean(text):
    text = whitespace_clean(basic_clean(text))
    return text


def flush():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()


@contextlib.contextmanager
def suppress_stderr():
    """Temporarily redirect stderr to devnull"""
    with open(os.devnull, 'w') as devnull:
        old_stderr = os.dup(2)
        os.dup2(devnull.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(old_stderr, 2)
            os.close(old_stderr)


# Load model once using low-level API
def load_encoder_model(model_path=MODEL_PATH):
    with suppress_stderr():
        params = llama_cpp.llama_model_default_params()
        params.n_gpu_layers = -1
        model = llama_cpp.llama_model_load_from_file(
            model_path.encode("utf-8"), params
        )
        vocab = llama_cpp.llama_model_get_vocab(model)

        cparams = llama_cpp.llama_context_default_params()
        cparams.n_ctx = 512
        cparams.n_batch = 512
        cparams.embeddings = True
        cparams.pooling_type = 0  # LLAMA_POOLING_TYPE_NONE
        ctx = llama_cpp.llama_new_context_with_model(model, cparams)

    return model, vocab, ctx


def get_raw_embeddings(prompt: str, model, vocab, ctx) -> np.ndarray:
    """Get raw embeddings using low-level API - matches exe exactly"""

    n_embd = llama_cpp.llama_n_embd(model)

    with suppress_stderr():
        prompt = prompt_clean(prompt)
        prompt_bytes = prompt.encode("utf-8")
        max_tokens = 512
        tokens = (llama_cpp.llama_token * max_tokens)()
        n_tokens = llama_cpp.llama_tokenize(
            vocab, prompt_bytes, len(prompt_bytes), tokens, max_tokens, True, False
        )

        batch = llama_cpp.llama_batch_get_one(tokens, n_tokens)
        llama_cpp.llama_encode(ctx, batch)

        embeddings_list = []
        for i in range(n_tokens):
            ptr = llama_cpp.llama_get_embeddings_ith(ctx, i)
            emb = np.ctypeslib.as_array(ptr, shape=(n_embd,)).copy()
            embeddings_list.append(emb)

    return np.stack(embeddings_list).astype(np.float32)


TARGET_LENGTH = 512
EXPECTED_EMBEDDING_DIM = 4096


def create_embeddings(
    prompt, model, vocab, ctx, device="cuda", target_len=TARGET_LENGTH
):
    hidden_states = get_raw_embeddings(prompt, model, vocab, ctx)
    prompt_embeds = torch.from_numpy(hidden_states).to(device, dtype=torch.float32).unsqueeze(0)

    if prompt_embeds.size(-1) != EXPECTED_EMBEDDING_DIM:
        raise RuntimeError(
            f"Expected UMT5 embedding width {EXPECTED_EMBEDDING_DIM}, "
            f"got {prompt_embeds.size(-1)}"
        )

    seq_len = prompt_embeds.size(1)
    if seq_len < target_len:
        prompt_embeds = F.pad(prompt_embeds, (0, 0, 0, target_len - seq_len))

    return prompt_embeds


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, vocab, ctx = load_encoder_model()

    input_prompt = """Medium shot of a small, old-fashioned shop interior, shelves sparsely stocked and slightly
    dusty. A blonde woman in a red dress and apron stands behind the wooden counter, hands resting lightly on its
    surface. She looks toward the empty doorway, waiting. The camera performs a slow dolly in, keeping her centered.
    Soft, diffused light enters from the front window, casting gentle shadows across the shop. The atmosphere feels
    quiet and still, with a subdued, slightly melancholic tone and natural, muted textures."""

    input_prompt = prompt_clean(input_prompt)

    prompt_embeds = create_embeddings(input_prompt, model, vocab, ctx, device=device, target_len=TARGET_LENGTH)
    print(f"Final shape: {prompt_embeds.shape}")

    del model, vocab, ctx
    flush()
