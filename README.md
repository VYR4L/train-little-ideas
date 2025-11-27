# 🧨 Train Little Ideas

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13.5-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.9.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Unsloth-2025.11.4-FFD700?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Transformers-4.57.2-FF6F00?style=for-the-badge&logo=transformers&logoColor=white" />
</p>

<p align="center">
  Treinamento de modelos de linguagem customizados com LoRA, usando Unsloth, PyTorch e HuggingFace Transformers. Projeto focado em fine-tuning de LLMs com dataset customizado e personagem fictício 'Zé Pólvora'.
</p>

<p align="center">
  <em>O nome <strong>Little Ideas</strong> é uma brincadeira com o termo "Poucas ideia" — alguém com pavio curto, direto e sem paciência para conversa fiada.</em>
</p>

---

## 🎯 Sobre o Projeto

Este projeto realiza o fine-tuning de modelos de linguagem (LLMs) utilizando técnicas eficientes de adaptação (LoRA) e o framework Unsloth. O objetivo é treinar um assistente fictício, 'Zé Pólvora', com respostas agressivas e bem-humoradas, baseadas em um dataset customizado.

### 🔧 Principais Tecnologias

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Unsloth](https://img.shields.io/badge/Unsloth-FFD700?style=for-the-badge)
![Transformers](https://img.shields.io/badge/Transformers-FF6F00?style=for-the-badge&logo=transformers&logoColor=white)
![TRL](https://img.shields.io/badge/TRL-24.0-00BFFF?style=for-the-badge)
![Datasets](https://img.shields.io/badge/Datasets-4.3.0-4B8BBE?style=for-the-badge)

## ✨ Características

- Fine-tuning de LLMs com LoRA (Low-Rank Adaptation)
- Dataset customizado com personagem fictício
- Treinamento eficiente com Unsloth
- Suporte a quantização 4-bit
- Configuração flexível via dataclass
- Geração automática de dataset com OpenAI/Groq

## 🚀 Funcionalidades

### 🧩 Dataset
- Geração automática de dataset com respostas personalizadas
- Injeção de vocativos e frases de efeito
- Checkpoint automático durante geração
- Resume automático em caso de falha

### 🏋️‍♂️ Treinamento
- Fine-tuning com LoRA e Unsloth
- Suporte a FP16/BF16
- Configuração de batch size, learning rate, steps, seed
- Salvamento automático do modelo e tokenizer

### ⚙️ Configuração
- Configuração centralizada em `config/settings.py`
- Customização de prompts, vocativos e parâmetros de treinamento

## 📁 Estrutura do Projeto

```
train-little-ideas/
├── main.py                # Script principal de treinamento
├── requirements.txt       # Dependências do projeto
├── config/
│   ├── __init__.py
│   └── settings.py        # Configurações e prompts
├── core/
│   ├── __init__.py
│   ├── data_processing.py # Processamento do dataset
│   └── trainer_wrapper.py # Wrapper do treinamento
├── dataset/
│   ├── dataset_little_ideas.jsonl      # Dataset principal
│   └── dataset_little_ideas_backup.jsonl
├── utils/
│   └── generate_dataset.py # Geração automática do dataset
```

## ⚙️ Configuração do Ambiente

### 1. Instalação das Dependências

Recomenda-se o uso de ambiente virtual (venv ou conda).

```sh
pip install -r requirements.txt
```

### 2. Variáveis de Ambiente

Crie um arquivo `.env` na raiz do projeto com suas credenciais OpenAI/Groq:

```env
CLIENT=groq # ou openai
API_KEY=sk-xxxxxx
```

### 3. Execução do Treinamento

```sh
python main.py
```

O modelo treinado será salvo na pasta `models/`.

### 4. Geração do Dataset

```sh
python utils/generate_dataset.py
```

## 📝 Licença

MIT

---

<p align="center">
  Desenvolvido com 💜 por Felipe Kravec Zanatta
</p>
