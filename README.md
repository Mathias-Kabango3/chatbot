# Medical QA Assistant

A fine-tuned Large Language Model for medical question answering, powered by TinyLlama with LoRA adapters.

## Project Structure

```
chatbot/
├── app.py                 # Main Gradio web application
├── requirements.txt       # Python dependencies
├── README.md              # This file
│
├── model/                 # Fine-tuned model files
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── chat_template.jinja
│
├── src/                   # Source code modules
│   ├── __init__.py
│   ├── model_loader.py    # Model loading utilities
│   ├── inference.py       # Text generation functions
│   └── health_filter.py   # Health topic filtering
│
├── docs/                  # Documentation
│   ├── Medical_QA_LLM_Project_Report.docx
│   ├── Medical_QA_LLM_Project_Report.md
│   └── ...
│
├── scripts/               # Utility scripts
│   ├── create_report.py
│   └── upload_to_hub.py
│
└── Medical_QA_LLM_FineTuning.ipynb  # Training notebook
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
python app.py
```

The application will start at `http://localhost:7860` and generate a public shareable link.

## Features

- **Health-Focused**: Only answers medical and health-related questions
- **Fine-Tuned Model**: TinyLlama 1.1B fine-tuned on MedQuAD dataset
- **Parameter Efficient**: Uses LoRA adapters (only 0.3% trainable parameters)
- **Clean Interface**: Accessible UI with high contrast colors
- **Configurable**: Adjustable generation parameters (temperature, top-p, etc.)

## Model Details

| Component | Details |
|-----------|---------|
| Base Model | TinyLlama/TinyLlama-1.1B-Chat-v1.0 |
| Fine-tuning Method | LoRA (Low-Rank Adaptation) |
| Training Dataset | MedQuAD (Medical QA Dataset) |
| LoRA Rank | 8 |
| LoRA Alpha | 16 |
| Target Modules | q_proj, k_proj, v_proj, o_proj |

## Health Topic Filter

The assistant is restricted to health and medical topics only. It will politely decline to answer:
- Geography questions
- Cooking recipes
- Sports and entertainment
- Programming and technical topics
- Other non-medical subjects

## Requirements

- Python 3.8+
- PyTorch 2.0+
- transformers
- peft
- gradio

## License

This project is for educational purposes. The base model (TinyLlama) is licensed under Apache 2.0.
