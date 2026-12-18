from pathlib import Path

import torch

path = Path("results/embeddings/camembert_base/batch_00000.pt")

data = torch.load(path, map_location="cpu", weights_only=True)

print(data.keys())
print(data["sentence_indices"])

for layer, sentences in data["subtoken"].items():
    print(f"Layer {layer}")

    for sentence_index, embeddings in enumerate(sentences):
        print(
            f"    Sentence {sentence_index}: shape={embeddings.shape}, dtype={embeddings.dtype}"
        )
