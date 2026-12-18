import torch

from src.load_models import get_model_info, load_model

tokenizer, model = load_model(
    model_id="almanach/camembert-base",
    device="auto",
)

print(get_model_info(model))

inputs = tokenizer(
    "J'essaie d'ajouter un modèle pour vérifier ses sorties",
    return_tensors="pt",
)

inputs = {
    key: value.to(next(model.parameters()).device) for key, value in inputs.items()
}

with torch.inference_mode():
    outputs = model(**inputs)

print("Nombre d'états cachés :", len(outputs.hidden_states))
print("Dimensions de l'état initial :", outputs.hidden_states[0].shape)
print("Dimensions de la dernière couche :", outputs.hidden_states[-1].shape)
