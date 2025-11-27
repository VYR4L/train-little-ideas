import pandas as pd
from openai import OpenAI
from datasets import load_dataset
import time
import random
from dotenv import load_dotenv
import os
from pathlib import Path
import sys

root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

from config.settings import START_VOCATIVES, END_VOCATIVES, SYSTEM_PROMPT

load_dotenv()

CLIENT = os.getenv("CLIENT")
API_KEY = os.getenv("API_KEY")

if CLIENT == "groq":
    client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=API_KEY)
    MODEL_NAME = "llama-3.3-70b-versatile"
else:
    client = OpenAI(api_key=API_KEY)
    MODEL_NAME = "gpt-3.5-turbo"

def inject_hate(texto):
    if random.random() > 0.3:
        texto = random.choice(START_VOCATIVES) + texto[0].lower() + texto[1:]
    if random.random() > 0.7:
        if not texto.endswith((".", "!", "?")):
            texto += "."
        texto += random.choice(END_VOCATIVES)
    return texto

def save_checkpoint(data, filename="dataset_little_ideas.jsonl"):
    """Salva o progresso atual para não perder tudo se der erro"""
    df = pd.DataFrame(data)
    df.to_json(filename, orient="records", lines=True, force_ascii=False)
    print(f"--- Checkpoint salvo com {len(data)} itens ---")

def generate_text(dataset_base, new_data):
    print("Gerando respostas grossas... (Aguarde)")
    
    # Define arquivo de saída
    OUTPUT_FILE = "dataset_little_ideas.jsonl"

    for i, line in enumerate(dataset_base):
        original_question = line['instruction']
        if line['input']:
            original_question += f"\nContexto: {line['input']}"

        # Loop de Tentativa (Retry Logic)
        max_retries = 5
        attempt = 0
        success = False

        while not success and attempt < max_retries:
            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Pergunta do usuário burro: {original_question}"}
                    ],
                    temperature=0.9,
                    max_tokens=150
                )
                
                goress_answer = response.choices[0].message.content
                
                if "desculpe" in goress_answer.lower() or "não posso" in goress_answer.lower():
                    resposta_final = inject_hate("A resposta tá no Google.")
                else:
                    resposta_final = inject_hate(goress_answer)
                
                entry = {
                    "messages": [
                        {"role": "system", "content": "Você é o Little Ideas, um assistente sem paciência."},
                        {"role": "user", "content": original_question},
                        {"role": "assistant", "content": resposta_final}
                    ]
                }
                
                new_data.append(entry)
                print(f"[{i}] Sucesso.")
                success = True # Sai do loop while
                
                # CHECKPOINT: Salva a cada 50 linhas
                if len(new_data) % 50 == 0:
                    save_checkpoint(new_data, OUTPUT_FILE)

            except Exception as e:
                error_msg = str(e)
                # Se for erro de Rate Limit (429)
                if "429" in error_msg or "Rate limit" in error_msg:
                    print(f"⚠️ Rate Limit atingido na linha {i}. Entrando em espera...")
                    
                    # Tenta ler o tempo que a API pediu (ex: "try again in 4m35s")
                    wait_time = 60 # Default 1 min
                    try:
                        # Procura números perto de "s" ou "m"
                        # Simplificação: Espera 5 minutos pra garantir
                        wait_time = 300 
                    except:
                        pass
                    
                    print(f"Dormindo por {wait_time} segundos...")
                    time.sleep(wait_time)
                    attempt += 1 # Tenta de novo a MESMA linha
                else:
                    # Se for outro erro, imprime e pula
                    print(f"Erro fatal na linha {i}: {e}")
                    success = True # Força saída para não travar infinito em erro de lógica
                    time.sleep(1)

if __name__ == "__main__":
    print("Baixando e embaralhando dataset base...")
    # Usando o dataset que funcionou pra você
    dataset_base = load_dataset("dominguesm/alpaca-data-pt-br", split="train").shuffle(seed=42).select(range(1000))
    
    new_data = []

    # Tenta carregar dados existentes se o arquivo já existir (Resume)
    try:
        if os.path.exists("dataset_little_ideas.jsonl"):
            print("Encontrado arquivo existente. Carregando para continuar...")
            df_exist = pd.read_json("dataset_little_ideas.jsonl", lines=True)
            new_data = df_exist.to_dict(orient="records")
            print(f"Já temos {len(new_data)} linhas prontas.")
            # Pula as linhas já feitas
            dataset_base = dataset_base.select(range(len(new_data), 1000))
    except Exception as e:
        print("Começando do zero.")

    generate_text(dataset_base, new_data)

    # Save final
    save_checkpoint(new_data)
    print("\n------------------------------------------------")
    print(f"Sucesso Total! {len(new_data)} linhas geradas.")