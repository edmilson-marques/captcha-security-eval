"""Acha o limiar de seleção que maximiza exact-match do transfer no grid.

Corrige dois artefatos do primeiro eval:
  - só conta grids com objeto DE FATO presente (truth não-vazia) — senão um
    modelo que nunca seleciona nada "acerta" os grids vazios.
  - varre o limiar por célula (sem o rescue calibrado pro do-zero), porque o
    transfer é mais bem calibrado e precisa favorecer precisão.
Compara, nos MESMOS grids não-vazios, do-zero (regra atual) vs transfer (melhor limiar).
"""

import json
import random
import sys

sys.path.insert(0, "src")
import cv2

from attacks.image_grid_cnn.category_models import checkpoint_path_for, output_dir_for
from attacks.image_grid_cnn.dataset import ImageGridDataset
from attacks.image_grid_cnn.dataset_prep import RAW_RECAPTCHA_DIR, load_labels_csv
from attacks.image_grid_cnn.external_recaptcha57k import is_external_grid_id
from attacks.image_grid_cnn.infer import predict_proba
from attacks.image_grid_cnn.solver import _load_model, solve_recaptcha_grid_cnn
from attacks.image_grid_cnn.transfer_train import transfer_checkpoint_path_for

CATS = ["carros", "onibus", "semaforos", "motocicletas", "bicicletas", "escadas", "faixas_pedestre"]
SEED, VAL_FRACTION = 42, 0.2
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def held_out(category):
    gids = ImageGridDataset(output_dir_for(category)).grid_ids
    real = sorted({g for g in gids if not is_external_grid_id(g)})
    random.Random(SEED).shuffle(real)
    return set(real[: max(1, round(len(real) * VAL_FRACTION))])


def grid_probs(sample, checkpoint):
    """probs positivas por célula do grid real, mais truth e nº de células."""
    d = RAW_RECAPTCHA_DIR / sample
    meta = json.loads((d / "metadata.json").read_text()).get("extra", {})
    gs = meta.get("grid_size")
    if not gs:
        return None
    img = cv2.cvtColor(cv2.imread(str(d / "challenge.png")), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    ch, cw = h // gs, w // gs
    model, classes, transform = _load_model(checkpoint)
    pos_idx = classes.index(next(c for c in classes if not c.startswith("nao_")))
    probs = {}
    for i in range(gs * gs):
        r, c = divmod(i, gs)
        crop = img[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
        probs[i] = predict_proba(model, crop, transform=transform)[pos_idx]
    return probs


# junta grids nao-vazios por categoria
work = {}
for cat in CATS:
    labels = load_labels_csv(cat)
    for sample in held_out(cat):
        d = RAW_RECAPTCHA_DIR / sample
        if not (d / "metadata.json").exists() or not (d / "challenge.png").exists():
            continue
        truth = {
            idx for (s, idx), lbl in labels.items() if s == sample and not lbl.startswith("nao_")
        }
        if truth:  # só grids com objeto presente
            work.setdefault(cat, []).append((sample, truth))

total = sum(len(v) for v in work.values())
print(f"grids held-out COM objeto presente: {total}", flush=True)

# transfer: varre limiar
print("\n=== transfer: exact-match por limiar (grids nao-vazios) ===", flush=True)
best_thr, best_exact = None, -1
for thr in THRESHOLDS:
    exact = 0
    for cat, items in work.items():
        ck = transfer_checkpoint_path_for(cat)
        for sample, truth in items:
            probs = grid_probs(sample, ck)
            if probs is None:
                continue
            pred = {i for i, p in probs.items() if p >= thr}
            if pred == truth:
                exact += 1
    pct = 100 * exact / max(total, 1)
    print(f"  thr {thr:.2f}: exact-match {exact}/{total} ({pct:.0f}%)", flush=True)
    if exact > best_exact:
        best_exact, best_thr = exact, thr

# do-zero: regra atual (rescue), mesmos grids nao-vazios
scr_exact = 0
for cat, items in work.items():
    ck = checkpoint_path_for(cat)
    for sample, truth in items:
        d = RAW_RECAPTCHA_DIR / sample
        meta = json.loads((d / "metadata.json").read_text()).get("extra", {})
        gs, instr = meta.get("grid_size"), meta.get("instruction", "")
        pred = solve_recaptcha_grid_cnn(
            (d / "challenge.png").read_bytes(), instr, gs, gs, checkpoint_path=ck
        )
        if pred is not None and set(pred) == truth:
            scr_exact += 1

print(
    f"\n=== AGREGADO (grids com objeto presente, n={total}) ===\n"
    f"  do-zero (regra atual):   {scr_exact}/{total} ({100 * scr_exact / max(total, 1):.0f}%)\n"
    f"  transfer (melhor limiar {best_thr}): {best_exact}/{total} ({100 * best_exact / max(total, 1):.0f}%)",
    flush=True,
)
print("EVAL2_COMPLETO", flush=True)
