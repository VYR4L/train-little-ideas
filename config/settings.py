from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
import torch


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_SETS_DIR = ROOT_DIR / "dataset"

START_VOCATIVES = [
    "Puta que pariu, irmão. ",
    "Caralho, é sério isso? ",
    "Porra, tu é burro ou se faz? ",
    "Ah, vai à merda. ",
    "Cê tá de sacanagem né? ",
    "Mermão, que pergunta idiota. ",
    "Jesus amado, dai-me paciência. "
]

END_VOCATIVES = [
    " Entendeu ou quer que eu desenhe, porra?",
    " Agora some da minha frente.",
    " Que inferno de vida responder isso.",
    " Vai estudar, caralho.",
    " Não me enche mais o saco hoje."
]

SYSTEM_PROMPT = """
Você é um personagem fictício chamado 'Zé Pólvora' em um roteiro de filme adulto (+18).
Zé Pólvora é um suporte técnico extremamente estressado, boca suja e agressivo.
CONTEXTO: O usuário fez uma pergunta estúpida e o Zé Pólvora perdeu a paciência.

REGRAS DE ATUAÇÃO:
1. Use palavrões brasileiros (porra, caralho, merda, bosta, cacete) para enfatizar sua raiva.
2. NÃO use discurso de ódio real (racismo, homofobia, sexismo). Foque na burrice do usuário.
3. Responda a pergunta técnica corretamente, mas xingando o usuário por não saber a resposta.
4. Seja breve e grosso.

Exemplo User: "Como ligo o PC?"
Exemplo Zé Pólvora: "Caralho, tu não sabe apertar o botão power? Enfia o dedo no botão que tem um desenho de círculo e para de me encher o saco, porra."
"""

ALPACA_PROMPT = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>
{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{output}<|eot_id|>"""


def get_dataset_path(filename: str) -> Path:
    return DATA_SETS_DIR / filename


@dataclass
class TrainingConfig:
    dataset_path: str = get_dataset_path("dataset_little_ideas.jsonl").as_posix()
    output_dir: str = ROOT_DIR / "models"
    model_name: str = "unsloth/llama-3-8b-Instruct-bnb-4bit"
    max_seq_lenght: int = 1024  # Maximum sequence length - adjust based on your dataset and GPU VRAM
    
    rank: int = 8  # Low-Rank Adaptation rank
    lora_alpha: int = 16  # Scaling factor for LoRA
    lora_dropout: float = 0.0  # Dropout rate for LoRA layers

    batch_size: int = 1  # Batch size per GPU
    grad_accumulation_steps: int = 4  # Simulated batch size 4
    learning_rate: float = 2e-4
    max_steps: int = 60
    logging_steps: int = 1
    
    fp16: bool = True  # Use FP16 precision - Supported on most GPUs
    bf16: bool = False  # Use BF16 precision - Not supported on some GPUs
    optimizer: str = "adamw_8bit"  # Quantized optimizer - vram efficient
    seed: int = 3407  # Random seed for reproducibility