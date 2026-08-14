from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments, EarlyStoppingCallback
from pathlib import Path
from config.settings import TrainingConfig
from .data_processing import DataProcessor


class LittleIdeasTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.model = None
        self.tokenizer = None

    def setup_model(self):
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name = self.config.model_name,
            max_seq_length = self.config.max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )

        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=self.config.rank,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=self.config.seed,
        )

    def _get_last_checkpoint(self) -> str | None:
        """Detecta o último checkpoint disponível no diretório de output."""
        output_dir = Path(self.config.output_dir)
        
        if not output_dir.exists():
            return None
        
        # Procura por diretórios de checkpoint (formato: checkpoint-N)
        checkpoints = [
            d for d in output_dir.iterdir() 
            if d.is_dir() and d.name.startswith("checkpoint-")
        ]
        
        if not checkpoints:
            return None
        
        # Retorna o checkpoint com o número maior (mais recente)
        last_checkpoint = max(checkpoints, key=lambda x: int(x.name.split("-")[-1]))
        print(f"Checkpoint encontrado: {last_checkpoint}")
        return str(last_checkpoint)

    def train(self):
        if not self.model:
            self.setup_model()

        processor = DataProcessor(self.tokenizer)
        train_dataset, eval_dataset = processor.get_processed_dataset(
            self.config.dataset_path,
            test_size=0.1,
            seed=self.config.seed
        )
        
        print(f"Dataset dividido: {len(train_dataset)} train, {len(eval_dataset)} eval")

        # Detectar último checkpoint se configurado
        resume_checkpoint = None
        if self.config.resume_from_checkpoint:
            resume_checkpoint = self._get_last_checkpoint()
            if resume_checkpoint:
                print(f"Retomando treinamento do checkpoint: {resume_checkpoint}")
            else:
                print("Nenhum checkpoint encontrado. Iniciando do zero.")

        # Configurar callbacks
        callbacks = []
        
        # Early Stopping Callback
        early_stopping = EarlyStoppingCallback(
            early_stopping_patience=self.config.early_stopping_patience,
            early_stopping_threshold=self.config.early_stopping_threshold
        )
        callbacks.append(early_stopping)

        # Configuração do trainer do Hugging Face/TRL
        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,  # ESSENCIAL para early stopping
            dataset_text_field="text",
            max_seq_length=self.config.max_seq_length,
            dataset_num_proc=2,
            packing=False,
            callbacks=callbacks,
            args=TrainingArguments(
                per_device_train_batch_size=self.config.batch_size,
                gradient_accumulation_steps=self.config.grad_accumulation_steps,
                warmup_steps=5,
                max_steps=self.config.max_steps,
                learning_rate=self.config.learning_rate,
                fp16=self.config.fp16,
                bf16=self.config.bf16,
                logging_steps=self.config.logging_steps,
                optim=self.config.optimizer,
                weight_decay=0.01,
                lr_scheduler_type="linear",
                seed=self.config.seed,
                output_dir=self.config.output_dir,
                # Configuração de checkpoint
                save_strategy=self.config.save_strategy,
                save_steps=self.config.save_steps,
                save_total_limit=self.config.save_total_limit,
                # Configuração de avaliação e early stopping
                evaluation_strategy=self.config.evaluation_strategy,
                eval_steps=self.config.eval_steps,
                load_best_model_at_end=self.config.load_best_model_at_end,
                metric_for_best_model=self.config.metric_for_best_model,
                greater_is_better=self.config.greater_is_better,
            )
        )

        print("Iniciando treinamento...")
        trainer_stats = trainer.train(resume_from_checkpoint=resume_checkpoint)
        print(f"Treinamento concluído. Stats: {trainer_stats}")
            
        self.model.save_pretrained(self.config.output_dir)
        self.tokenizer.save_pretrained(self.config.output_dir)
        print(f"Modelo salvo em: {self.config.output_dir}")