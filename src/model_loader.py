"""
Model Loader Module for Medical QA Assistant
=============================================

Handles loading the fine-tuned TinyLlama model with LoRA adapters.
"""

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


# Configuration
BASE_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")


def load_model(model_path: str = None):
    """
    Load the fine-tuned model with LoRA adapters.
    
    Args:
        model_path: Path to the LoRA adapter files. Defaults to ./model/
        
    Returns:
        tuple: (model, tokenizer)
    """
    if model_path is None:
        model_path = MODEL_DIR
    
    print("=" * 60)
    print("Loading Medical QA Model...")
    print("=" * 60)
    
    # Check for GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Load tokenizer from local model directory first, fallback to base model
    print("Loading tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        print(f"  Loaded tokenizer from: {model_path}")
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL_NAME,
            trust_remote_code=True
        )
        print(f"  Loaded tokenizer from: {BASE_MODEL_NAME}")
    
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Load base model
    # For CPU: Don't use device_map="auto" as it causes offloading issues
    print("Loading base model...")
    if device == "cuda":
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        # CPU mode: Load without device_map to avoid offloading issues
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    
    # Load LoRA adapters
    adapter_config = os.path.join(model_path, "adapter_config.json")
    adapter_weights = os.path.join(model_path, "adapter_model.safetensors")
    adapter_weights_bin = os.path.join(model_path, "adapter_model.bin")
    
    if os.path.exists(adapter_config) and (os.path.exists(adapter_weights) or os.path.exists(adapter_weights_bin)):
        print(f"Loading LoRA adapters from {model_path}...")
        try:
            model = PeftModel.from_pretrained(base_model, model_path)
            print("[OK] Fine-tuned model loaded successfully!")
        except Exception as e:
            print(f"[WARNING] Could not load LoRA adapters: {e}")
            print("[INFO] Using base model only.")
            model = base_model
    else:
        print("[WARNING] No LoRA adapters found. Using base model only.")
        model = base_model
    
    # Move to device explicitly for CPU
    if device == "cpu":
        model = model.to("cpu")
    
    # Set to evaluation mode
    model.eval()
    
    print("=" * 60)
    print("[OK] Model ready for inference!")
    print("=" * 60)
    
    return model, tokenizer
