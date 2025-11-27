from config.settings import TrainingConfig
from core.trainer_wrapper import LittleIdeasTrainer
import torch
import gc


def main():
    # Configuração de treinamento
    torch.cuda.empty_cache()
    gc.collect()

    try:
        config = TrainingConfig()

        print(f"Configuração carregada. Usando device: {torch.cuda.get_device_name(0)}")
        print(f"VRAM Total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

        trainer = LittleIdeasTrainer(config)
        trainer.train()

    except Exception as e:
        print(f"Erro durante o treinamento: {e}")


if __name__ == "__main__":
    main()