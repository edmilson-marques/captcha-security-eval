"""Treina e salva a variante transfer das 7 categorias, com tabela P/R/F1."""

import sys

sys.path.insert(0, "src")
from attacks.image_grid_cnn.transfer_train import train_transfer

CATS = ["carros", "onibus", "semaforos", "motocicletas", "bicicletas", "escadas", "faixas_pedestre"]

print(
    f"{'categoria':16s} {'treino':>7} {'pos':>5} {'val':>5} {'prec':>5} {'rec':>5} {'F1':>5}",
    flush=True,
)
rows = []
for cat in CATS:
    m = train_transfer(cat, save=True)
    rows.append((cat, m))
    print(
        f"{cat:16s} {m['train_size']:7d} {m['n_pos_train']:5d} {m['val_size']:5d} "
        f"{100 * m['precision']:4.0f}% {100 * m['recall']:4.0f}% {100 * m['f1']:4.0f}%",
        flush=True,
    )

f1s = [m["f1"] for _, m in rows]
print(
    f"\nF1 medio: {100 * sum(f1s) / len(f1s):.0f}% | checkpoints salvos em data/models/*_transfer.pt",
    flush=True,
)
print("TREINO_COMPLETO", flush=True)
