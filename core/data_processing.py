from datasets import load_dataset
from config.settings import ALPACA_PROMPT


class DataProcessor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def _formatting_function(self, examples):
        conversations = examples["messages"]
        texts = []

        for conversation in conversations:
            system = conversation[0]["content"]
            user = conversation[1]["content"]
            assistant = conversation[2]["content"]

            prompt = ALPACA_PROMPT.format(
                system_prompt=system,
                user_prompt=user,
                output=assistant
            )

            texts.append(prompt + self.tokenizer.eos_token)
        
        return {"text": texts}
    
    def get_processed_dataset(self, file_path: str, test_size: float = 0.1, seed: int = 3407):
        """Carrega e processa o dataset, dividindo em train e eval."""
        dataset = load_dataset("json", data_files=file_path, split="train")
        dataset = dataset.map(self._formatting_function, batched=True)
        
        # Divide em train e eval
        split = dataset.train_test_split(test_size=test_size, seed=seed)
        
        return split["train"], split["test"]