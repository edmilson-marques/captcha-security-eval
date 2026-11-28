"""Solver de grid do reCAPTCHA via CNN treinado, por categoria -- Nov/2026.

Alternativa ao solver de visão via LLM (`attacks.llm_vision_solver.
solve_recaptcha_grid_adaptive_vote`): aqui cada célula do grid é recortada
(divisão regular, sem segmentação -- ver `dataset_prep.extract_cells`) e
classificada por uma CNN pequena treinada sobre células reais rotuladas
manualmente (ver `build_dataset.py`/`category_models.py` sobre origem e
limitação do rótulo).

**Escopo explícito, não contorná-lo em silêncio**: a categoria da instrução
é resolvida via `dataset_prep.CATEGORY_KEYWORDS`; `solve_recaptcha_grid_cnn`
só tenta resolver quando existe um checkpoint treinado pra essa categoria em
`data/models/` (ver `category_models.checkpoint_path_for`) -- categoria sem
dado de treino suficiente (pontes, faixas de pedestre, escadas, montanhas,
no momento) retorna `None` (fora de escopo), nunca uma classificação
arriscada fora do que foi medido.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from attacks.image_grid_cnn.category_models import checkpoint_path_for
from attacks.image_grid_cnn.dataset_prep import CATEGORY_KEYWORDS
from attacks.image_grid_cnn.infer import predict_proba
from attacks.image_grid_cnn.model import build_model

_MODEL_CACHE: dict[str, tuple[torch.nn.Module, list[str], object, float | None]] = {}

# ver a explicação completa e a calibração em `solve_recaptcha_grid_cnn`.
RESCUE_FACTOR = 0.3

# Limiar fixo de seleção da variante transfer (probabilidade bem calibrada por
# conta do peso de classe). Varredura em 242 grids reais held-out (2026-11-28)
# mostrou exact-match praticamente plano em 0.5-0.8 (19-20%), com pico em 0.70;
# a heurística de resgate da rede do zero não se aplica a este modelo.
TRANSFER_SELECT_THRESHOLD = 0.70


def _load_model(checkpoint_path: Path) -> tuple[torch.nn.Module, list[str], object, float | None]:
    """Carrega (e cacheia) um checkpoint, montando a arquitetura certa.

    Suporta as duas variantes do projeto: a rede do zero (`arch` ausente ou
    `"scratch"`, `build_model`, transform 64px/0.5, seleção por resgate) e a
    transfer-learning (`arch="transfer"`, `build_transfer_model`, transform
    160px/ImageNet, seleção por limiar fixo). Retorna
    `(modelo, classes, transform, select_threshold)` — `select_threshold=None`
    sinaliza "use a heurística de resgate" (rede do zero).
    """
    key = str(checkpoint_path)
    if key not in _MODEL_CACHE:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("arch") == "transfer":
            from attacks.image_grid_cnn.transfer_model import (
                TRANSFER_TRANSFORM,
                build_transfer_model,
            )

            model = build_transfer_model(num_classes=len(checkpoint["classes"]))
            transform = TRANSFER_TRANSFORM
            threshold = TRANSFER_SELECT_THRESHOLD
        else:
            model = build_model(num_classes=len(checkpoint["classes"]))
            transform = None  # predict_proba usa o default do zero
            threshold = None
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        _MODEL_CACHE[key] = (model, checkpoint["classes"], transform, threshold)
    return _MODEL_CACHE[key]


def resolve_checkpoint(instruction: str) -> Path | None:
    """Mapeia a instrução do desafio pra um checkpoint treinado via
    `CATEGORY_KEYWORDS`, ou `None` se a categoria não tiver modelo treinado
    (fora de escopo)."""
    lowered = instruction.lower()
    for keyword, category in CATEGORY_KEYWORDS.items():
        if keyword in lowered:
            checkpoint_path = checkpoint_path_for(category)
            # Prefere a variante transfer-learning quando treinada (precisão por
            # célula bem maior que a do zero -- ver transfer_train/monografia);
            # cai pra rede do zero se só ela existir.
            transfer_path = checkpoint_path.with_name(
                checkpoint_path.name.replace("_cnn.pt", "_transfer.pt")
            )
            if transfer_path.exists():
                return transfer_path
            return checkpoint_path if checkpoint_path.exists() else None
    return None


def solve_recaptcha_grid_cnn(
    screenshot_png: bytes,
    instruction: str,
    grid_rows: int,
    grid_cols: int,
    checkpoint_path: Path | None = None,
) -> list[int] | None:
    """Classifica cada célula do grid; retorna os índices do objeto-alvo ou
    `None` fora de escopo.

    Mesma assinatura de entrada que o solver via LLM (screenshot do grid +
    instrução + dimensões), pra ser um substituto direto em
    `experiments.live`. `grid_rows`/`grid_cols` precisam ser iguais (grids
    quadrados, única forma observada ao vivo neste estudo). `checkpoint_path`
    permite forçar um modelo específico; por padrão é resolvido a partir da
    instrução (ver `resolve_checkpoint`).
    """
    resolved_checkpoint = checkpoint_path or resolve_checkpoint(instruction)
    if resolved_checkpoint is None:
        return None

    # cv2.imdecode devolve BGR (convenção do OpenCV); o treino usa imagens RGB
    # (extract_cells/cv2.imwrite fazem essa troca de forma transparente ao
    # salvar em disco) -- sem este cvtColor, todo recorte ia pro modelo com
    # vermelho/azul trocados (achado ao vivo em 2026-11-06, revendo por que a
    # acurácia real ficava tão abaixo da validação offline).
    image = cv2.cvtColor(
        cv2.imdecode(np.frombuffer(screenshot_png, dtype=np.uint8), cv2.IMREAD_COLOR),
        cv2.COLOR_BGR2RGB,
    )
    height, width = image.shape[:2]
    cell_h, cell_w = height // grid_rows, width // grid_cols

    model, classes, transform, select_threshold = _load_model(resolved_checkpoint)
    positive_class = next(c for c in classes if not c.startswith("nao_"))
    positive_idx = classes.index(positive_class)

    positive_probs: dict[int, float] = {}
    for index in range(grid_rows * grid_cols):
        row, col = divmod(index, grid_cols)
        y, x = row * cell_h, col * cell_w
        crop = image[y : y + cell_h, x : x + cell_w]
        positive_probs[index] = predict_proba(model, crop, transform=transform)[positive_idx]

    # Variante transfer: probabilidade bem calibrada -> limiar fixo direto, sem
    # a heurística de resgate (que foi calibrada pra rede do zero e aqui só
    # adiciona falso-positivo, derrubando o exact-match -- ver sweep 2026-11-28).
    if select_threshold is not None:
        return [index for index, prob in positive_probs.items() if prob >= select_threshold]

    confident = [prob for prob in positive_probs.values() if prob > 0.5]
    if not confident:
        return []

    # Um desafio real dificilmente tem só uma célula com o objeto-alvo --
    # um corte fixo de 0,5 por célula isolada ignora isso e perde células
    # genuínas que ficaram um pouco abaixo do limiar (achado do usuário,
    # 2026-11-08). Resgata células com confiança perto da média das já
    # confiantes, em vez de decidir cada célula sozinha.
    # RESCUE_FACTOR calibrado contra dado real held-out (2026-11-08,
    # scratchpad/calibrate_rescue_factor.py): 2832 células em 259 grids
    # nunca vistos pelos checkpoints atuais, varrendo 0.3-1.0. 0.3 deu o
    # melhor exact-match (22.4% vs 21.6% do baseline sem resgate) e o
    # melhor F1 (61.9% vs 61.0%) -- 0.5 (chute inicial) na real ficava
    # ABAIXO do baseline (20.8%). Diferenças pequenas (~1pp, perto do
    # ruído com esse n), mas 0.3 é o ponto com mais apoio no dado real.
    rescue_threshold = (sum(confident) / len(confident)) * RESCUE_FACTOR
    return [index for index, prob in positive_probs.items() if prob >= rescue_threshold]
