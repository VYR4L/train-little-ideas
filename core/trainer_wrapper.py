from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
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
            max_seq_length = self.config.max_seq_lenght,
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

    def train(self):
        if not self.model:
            self.setup_model()

        processor = DataProcessor(self.tokenizer)
        dataset = processor.get_processed_dataset(self.config.dataset_path)

        # Configuração do trainer do Hugging Face/TRL
        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=dataset,
            dataset_text_field="text",
            max_seq_length=self.config.max_seq_lenght,
            dataset_num_proc=2,
            packing=False,
            args=TrainingArguments(
                per_device_train_batch_size=self.config.batch_size,
                gradient_accumulation_steps=self.config.grad_accumulation,
                warmup_steps=5,
                max_steps=self.config.max_steps,
                learning_rate=self.config.learning_rate,
                fp16=self.config.fp16,
                bf16=self.config.bf16,
                logging_steps=self.config.logging_steps,
                optim=self.config.optim,
                weight_decay=0.01,
                lr_scheduler_type="linear",
                seed=self.config.seed,
                output_dir=self.config.output_dir,
            )
        )

        print("Iniciando treinamento...")
        trainer_stats = trainer.train()
        print(f"Treinamento concluído. Stats: {trainer_stats}")
            
        self.model.save_pretrained(self.config.output_dir)
        self.tokenizer.save_pretrained(self.config.output_dir)
        print(f"Modelo salvo em: {self.config.output_dir}")