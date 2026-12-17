import torch

from models import fen
from models import encoder_rev_eng

device = torch.device("cuda:0")


fen_model = fen.DnCNN().to(device)

pn_model = encoder_rev_eng.encoder(
    num_hidden=512
).to(device)

print("FEN initialized successfully.")
print("PN initialized successfully.")


checkpoint = torch.load(
    "checkpoints/11_model_set_1.pickle",
    map_location="cpu",
    weights_only=True
)

print("\nCheckpoint keys:")
print(list(checkpoint.keys()))


fen_model.load_state_dict(
    checkpoint["state_dict_cnn"],
    strict=True
)

pn_model.load_state_dict(
    checkpoint["state_dict_class"],
    strict=True
)


fen_model.eval()
pn_model.eval()

print("\nPretrained FEN loaded successfully!")
print("Pretrained PN loaded successfully!")