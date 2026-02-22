"""
Hugging Face Spaces App for Medical QA Assistant
Upload this file as app.py to your Hugging Face Space
"""

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import os

# ============================================================================
# CONFIGURATION - UPDATE THESE VALUES
# ============================================================================

# Your Hugging Face username and model repo name
HF_USERNAME = "YOUR_USERNAME"  # e.g., "johndoe"
MODEL_REPO = "medical-qa-tinyllama"  # The repo you uploaded to

# Base model
BASE_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Full path to your uploaded adapter
ADAPTER_REPO = f"{HF_USERNAME}/{MODEL_REPO}"

# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model():
    """Load the fine-tuned model from Hugging Face Hub"""
    print("Loading model...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Load model with or without quantization based on hardware
    if device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
    
    # Load LoRA adapters from Hub
    try:
        model = PeftModel.from_pretrained(base_model, ADAPTER_REPO)
        print(f"✅ Loaded fine-tuned adapters from {ADAPTER_REPO}")
    except Exception as e:
        print(f"⚠️ Could not load adapters: {e}")
        print("Using base model...")
        model = base_model
    
    model.eval()
    return model, tokenizer

# Load model at startup
print("=" * 60)
print("🏥 MEDICAL QA ASSISTANT - LOADING...")
print("=" * 60)
model, tokenizer = load_model()
print("✅ Model ready!")

# ============================================================================
# INFERENCE
# ============================================================================

def generate_response(question, temperature=0.7, max_tokens=256):
    """Generate a medical response"""
    if not question.strip():
        return "Please enter a medical question."
    
    messages = [
        {"role": "system", "content": "You are a helpful medical assistant. Provide accurate, informative answers to medical questions. Always recommend consulting a healthcare professional for specific medical advice."},
        {"role": "user", "content": question}
    ]
    
    try:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except:
        system_msg = "You are a helpful medical assistant. Provide accurate, informative answers to medical questions."
        prompt = f"<|system|>\n{system_msg}</s>\n<|user|>\n{question}</s>\n<|assistant|>\n"
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = inputs.to(model.device)
    input_length = inputs['input_ids'].shape[1]
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=0.9,
            top_k=50,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,
        )
    
    new_tokens = outputs[0][input_length:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    
    for marker in ['<|assistant|>', '<|user|>', '<|system|>', '</s>', '<s>']:
        response = response.replace(marker, '').strip()
    
    disclaimer = "\n\n⚠️ **Disclaimer**: This is an AI-generated response. Always consult with a qualified healthcare professional for medical advice."
    return response + disclaimer

# ============================================================================
# GRADIO INTERFACE
# ============================================================================

examples = [
    "What are the symptoms of diabetes?",
    "How is high blood pressure treated?",
    "What causes heart disease?",
    "What are the side effects of ibuprofen?",
    "How is asthma diagnosed?",
]

with gr.Blocks(title="🏥 Medical QA Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🏥 Medical Question-Answering Assistant
    ### Powered by Fine-tuned TinyLlama with LoRA on MedQuAD Dataset
    
    ⚠️ **Important**: This AI assistant is for **educational purposes only**. 
    Always consult a healthcare professional for medical advice.
    """)
    
    with gr.Row():
        with gr.Column():
            question = gr.Textbox(
                label="🔍 Your Medical Question",
                placeholder="e.g., What are the symptoms of diabetes?",
                lines=3
            )
            with gr.Accordion("⚙️ Settings", open=False):
                temperature = gr.Slider(0.1, 1.0, value=0.7, label="Temperature")
                max_tokens = gr.Slider(50, 512, value=256, step=50, label="Max Length")
            submit = gr.Button("🔎 Get Answer", variant="primary")
        
        with gr.Column():
            output = gr.Textbox(label="📋 Answer", lines=12)
    
    gr.Examples(examples=examples, inputs=question)
    
    submit.click(generate_response, [question, temperature, max_tokens], output)
    question.submit(generate_response, [question, temperature, max_tokens], output)

if __name__ == "__main__":
    demo.launch()
