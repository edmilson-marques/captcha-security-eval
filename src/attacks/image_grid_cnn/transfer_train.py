"""Treino de produção do classificador de célula por transfer learning (Nov/2026).

Mantém a `GridCellCNN` do zero intacta (ver `category_models.train`); aqui é a
variante transfer-learning, com três diferenças fundamentadas em teste real
(scratchpad/proof2-3, 2026-11-28):

1. **Só células reais** (exclui o dataset externo). Features pré-treinadas
   precisam de pouco dado; o externo inflava o treino em 5-10x sem ganho e a
   um custo de CPU alto. Treino real-only é mais rápido e mais honesto.
2. **Loss ponderada por classe.** As positivas são 18-33% do dataset; sem peso,
   o modelo tende ao "sempre negativo" (a acurácia da rede do zero ficava ABAIXO
   do baseline trivial da classe majoritária — ver monografia).
3. **Métrica por classe positiva (precisão/recall/F1), nunca acurácia.** Sob
   desbalanceamento, acurácia engana; o que importa pro grid é a precisão (um
   falso-positivo = clique errado = desafio falha).

O checkpoint grava `arch="transfer"` e `input_size`, pra o solver saber montar
o modelo e o pré-processamento certos (ver `solver._load_model`).
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from attacks.image_grid_cnn.category_models import checkpoint_path_for, output_dir_for
from attacks.image_grid_cnn.dataset import ImageGridDataset
from attacks.image_grid_cnn.external_recaptcha57k import is_external_grid_id
from attacks.image_grid_cnn.transfer_model import (
    INPUT_SIZE,
    TRANSFER_TRAIN_TRANSFORM,
    TRANSFER_TRANSFORM,
    build_transfer_model,
)


def transfer_checkpoint_path_for(category: str) -> Path:
    """Checkpoint da variante transfer — nome distinto do da rede do zero."""
    base = checkpoint_path_for(category)
    return base.with_name(base.name.replace("_cnn.pt", "_transfer.pt"))


def _real_grid_split(
    grid_ids: list[str], seed: int, val_fraction: float
) -> tuple[list[int], list[int]]:
    """Separa índices treino/val por GRID real (externo nunca cai na validação)."""
    real = sorted({g for g in grid_ids if not is_external_grid_id(g)})
    random.Random(seed).shuffle(real)
    val_grids = set(real[: max(1, round(len(real) * val_fraction))])
    val_idx = [i for i, g in enumerate(grid_ids) if g in val_grids]
    train_idx = [
        i
        for i, g in enumerate(grid_ids)
        if g not in val_grids and not is_external_grid_id(g)  # treino real-only
    ]
    return train_idx, val_idx


def _pos_metrics(model, eval_ds, indices, pos_idx: int, device: str) -> dict:
    """Precisão/recall/F1 da classe positiva no conjunto `indices`."""
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for x, y in DataLoader(Subset(eval_ds, indices), batch_size=64):
            pred = model(x.to(device)).argmax(1).cpu()
            tp += int(((pred == pos_idx) & (y == pos_idx)).sum())
            fp += int(((pred == pos_idx) & (y != pos_idx)).sum())
            fn += int(((pred != pos_idx) & (y == pos_idx)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def train_transfer(
    category: str,
    epochs: int = 12,
    lr: float = 5e-4,
    val_fraction: float = 0.2,
    seed: int = 42,
    device: str | None = None,
    save: bool = True,
) -> dict:
    """Treina a variante transfer de `category` e (por padrão) salva o checkpoint.

    Retorna as métricas da classe positiva no held-out real. `save=False` serve
    pra validação cruzada (treina e mede sem gravar).
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = output_dir_for(category)
    train_view = ImageGridDataset(out, transform=TRANSFER_TRAIN_TRANSFORM)
    eval_view = ImageGridDataset(out, transform=TRANSFER_TRANSFORM)
    classes = train_view.classes
    pos_idx = next(i for i, c in enumerate(classes) if not c.startswith("nao_"))

    train_idx, val_idx = _real_grid_split(train_view.grid_ids, seed, val_fraction)

    # peso de classe a partir da contagem real no treino
    labels = [eval_view[i][1] for i in train_idx]
    n_pos = sum(1 for lbl in labels if lbl == pos_idx)
    n = len(labels)
    weight = torch.zeros(len(classes))
    weight[pos_idx] = n / (2 * max(n_pos, 1))
    weight[1 - pos_idx] = n / (2 * max(n - n_pos, 1))

    model = build_transfer_model(num_classes=len(classes)).to(dev)
    crit = nn.CrossEntropyLoss(weight=weight.to(dev))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loader = DataLoader(Subset(train_view, train_idx), batch_size=32, shuffle=True)

    for _ in range(epochs):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            crit(model(x.to(dev)), y.to(dev)).backward()
            opt.step()

    metrics = _pos_metrics(model, eval_view, val_idx, pos_idx, dev)
    metrics.update({"val_size": len(val_idx), "train_size": len(train_idx), "n_pos_train": n_pos})

    if save:
        path = transfer_checkpoint_path_for(category)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "classes": classes,
                "arch": "transfer",
                "input_size": INPUT_SIZE,
            },
            path,
        )
        metrics["checkpoint"] = str(path)
    return metrics
