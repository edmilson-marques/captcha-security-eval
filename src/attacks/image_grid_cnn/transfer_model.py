"""Classificador de célula por transfer learning (variante de Nov/2026).

Alternativa à `GridCellCNN` treinada do zero (`model.py`): aqui um backbone
MobileNetV3-small **pré-treinado no ImageNet** é congelado e só uma cabeça
linear pequena é treinada sobre os rótulos reais do projeto. As categorias do
reCAPTCHA (carro, ônibus, bicicleta, semáforo...) são objetos que o ImageNet
já reconhece bem, então features pré-treinadas quebram o teto da rede do zero
(ver `experiments`/monografia: do-zero fica em ~76% por célula; a acurácia por
célula se multiplica no grid, pois resolver exige acertar todas as células).

Mantém a MESMA interface da rede do zero (um `nn.Module` que recebe um batch
de imagens e devolve logits por classe), para ser plugável no mesmo laço de
treino/inferência (`train.py`, `infer.py`, `solver.py`). O que muda é o
pré-processamento: 112px e normalização ImageNet, não 64px/0.5 — exigência do
backbone, não escolha arbitrária (ver `TRANSFER_TRANSFORM`).

A rede do zero **não** é removida: as duas coexistem para a comparação do TCC.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

# O backbone pré-treinado espera normalização ImageNet. 160px foi o que deu o
# melhor resultado medido (precisão por célula ~77% em carros); 112px com probe
# linear não melhorou sobre a rede do zero. Custo de CPU em 9 células/grid é
# sub-segundo, aceitável para o solver ao vivo.
INPUT_SIZE = 160
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

TRANSFER_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ]
)

# Augmentação leve só para o treino (mesma motivação de `category_models`:
# dataset pequeno de grids reais; sem isso a cabeça decora).
TRANSFER_TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ]
)


# Quantos blocos finais de `features` descongelar no fine-tuning. Um probe
# linear (0 blocos) NÃO melhorou sobre a rede do zero em teste real
# (2026-11-28); descongelar os últimos 3 blocos subiu a precisão por célula de
# ~44% para ~77% (carros) / ~62% (ônibus). Ver scratchpad/proof3 e a monografia.
UNFREEZE_LAST_BLOCKS = 3


class TransferCellClassifier(nn.Module):
    """MobileNetV3-small com fine-tuning parcial + cabeça, treinável por categoria.

    Os primeiros blocos ficam congelados (features genéricas do ImageNet) e os
    últimos `UNFREEZE_LAST_BLOCKS` + a cabeça são ajustados ao domínio reCAPTCHA.
    Devolve logits `num_classes`, igual à rede do zero, então encaixa no mesmo
    `train.train`/`infer.predict_proba`. Entrada 112px/ImageNet (ver transforms).
    """

    def __init__(self, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        for p in self.features.parameters():
            p.requires_grad = False
        for p in self.features[-UNFREEZE_LAST_BLOCKS:].parameters():
            p.requires_grad = True
        feat_dim = backbone.classifier[0].in_features  # 576 no MobileNetV3-small
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = torch.flatten(self.avgpool(self.features(x)), 1)
        return self.classifier(feats)


def build_transfer_model(num_classes: int) -> TransferCellClassifier:
    """Instancia o classificador de célula por transfer learning (fine-tuning parcial)."""
    return TransferCellClassifier(num_classes=num_classes)
