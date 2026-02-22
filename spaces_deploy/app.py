"""
Medical QA Assistant - Hugging Face Spaces Deployment
======================================================
"""

import os
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import re
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_REPO = "mathiaskabango/medical-qa-tinyllama"  # Your uploaded model

# ============================================================================
# HEALTH TOPIC FILTER
# ============================================================================

HEALTH_KEYWORDS = {
    "disease", "condition", "disorder", "syndrome", "illness", "sickness",
    "infection", "inflammation", "cancer", "tumor", "diabetes", "hypertension",
    "asthma", "arthritis", "alzheimer", "parkinson", "depression", "anxiety",
    "stroke", "heart attack", "covid", "flu", "cold", "fever", "pain",
    "heart", "lung", "liver", "kidney", "brain", "stomach", "intestine",
    "blood", "bone", "muscle", "nerve", "skin", "eye", "ear", "throat",
    "respiratory", "cardiovascular", "digestive", "nervous", "immune",
    "symptom", "ache", "cough", "fatigue", "nausea", "vomiting", "diarrhea",
    "headache", "dizziness", "swelling", "rash", "bleeding", "numbness",
    "treatment", "therapy", "medication", "medicine", "drug", "vaccine",
    "surgery", "operation", "diagnosis", "prognosis", "prevention",
    "cure", "remedy", "prescription", "dosage", "side effect",
    "doctor", "physician", "nurse", "hospital", "clinic", "emergency",
    "patient", "medical", "health", "healthcare", "clinical",
    "nutrition", "diet", "exercise", "fitness", "wellness", "mental health",
    "vitamin", "mineral", "supplement", "cholesterol", "blood pressure",
}

OFF_TOPIC_PATTERNS = [
    r"\b(capital|country|city|geography|population|president)\b",
    r"\b(cook|recipe|ingredient|bake|fry|boil)\b",
    r"\b(movie|film|actor|actress|celebrity|music|song)\b",
    r"\b(sports|football|basketball|soccer|tennis)\b",
    r"\b(programming|code|software|computer|algorithm)\b",
    r"\b(math|equation|calculate|algebra|geometry)\b",
    r"\b(weather|climate|temperature|rain|snow)\b",
    r"\b(travel|vacation|hotel|flight|tourism)\b",
]

OFF_TOPIC_RESPONSE = """I'm a Medical QA Assistant specialized in health and medical topics only.

I can help you with questions about:
- Diseases, conditions, and symptoms
- Treatments, medications, and therapies
- Preventive care and wellness
- Medical procedures and diagnostics
- Nutrition and healthy lifestyle

Please ask a health-related question, and I'll be happy to assist you."""


def is_health_related(question):
    question_lower = question.lower()
    health_matches = sum(1 for kw in HEALTH_KEYWORDS if kw in question_lower)
    off_topic_matches = sum(1 for p in OFF_TOPIC_PATTERNS if re.search(p, question_lower, re.IGNORECASE))
    return health_matches >= 1 and off_topic_matches == 0


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model():
    print("Loading Medical QA Model...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Load base model
    if device == "cuda":
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    
    # Load LoRA adapters from Hugging Face Hub
    print(f"Loading LoRA adapters from {ADAPTER_REPO}...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_REPO)
    model.eval()
    
    if device == "cpu":
        model = model.float()
    
    print("Model loaded successfully!")
    return model, tokenizer


# Load model at startup
model, tokenizer = load_model()


# ============================================================================
# INFERENCE
# ============================================================================

def generate_response(question, max_tokens=256, temperature=0.7):
    if not question.strip():
        return "Please enter a medical question."
    
    if not is_health_related(question):
        return OFF_TOPIC_RESPONSE
    
    messages = [
        {"role": "system", "content": "You are a helpful medical assistant. Provide accurate, informative answers to medical questions."},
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
    
    response += "\n\n---\nDisclaimer: This is AI-generated information. Always consult a healthcare professional for medical advice."
    
    return response


# ============================================================================
# GRADIO INTERFACE
# ============================================================================

examples = [
    ["What are the common symptoms of diabetes?"],
    ["How is high blood pressure treated?"],
    ["What causes heart disease?"],
    ["What are the side effects of ibuprofen?"],
    ["How is asthma diagnosed and managed?"],
]

with gr.Blocks(
    title="Medical QA Assistant",
    theme=gr.themes.Base(primary_hue="blue", neutral_hue="slate"),
    css="""
    .app-header { text-align: center; padding: 20px; background: #1a365d; border-radius: 8px; margin-bottom: 20px; }
    .app-header h1 { color: #ffffff; margin: 0; }
    .app-header p { color: #e2e8f0; margin: 8px 0 0 0; }
    .disclaimer-box { background-color: #fffbeb; border: 2px solid #d97706; padding: 16px; border-radius: 6px; margin: 16px 0; color: #92400e; }
    """
) as demo:
    
    gr.HTML("""
    <div class="app-header">
        <h1>Medical QA Assistant</h1>
        <p>AI-Powered Medical Question Answering</p>
    </div>
    """)
    
    gr.HTML("""
    <div class="disclaimer-box">
        <strong>Important Medical Disclaimer</strong><br>
        This AI assistant is for educational and informational purposes only.
        It is NOT a substitute for professional medical advice, diagnosis, or treatment.
        Always consult a qualified healthcare provider for medical decisions.
    </div>
    """)
    
    with gr.Row():
        with gr.Column():
            question_input = gr.Textbox(
                label="Your Medical Question",
                placeholder="Enter your medical question here...",
                lines=4,
            )
            
            with gr.Accordion("Advanced Settings", open=False):
                max_tokens = gr.Slider(50, 512, value=256, step=50, label="Max Response Length")
                temperature = gr.Slider(0.1, 1.0, value=0.7, step=0.1, label="Temperature")
            
            with gr.Row():
                submit_btn = gr.Button("Get Answer", variant="primary")
                clear_btn = gr.Button("Clear")
        
        with gr.Column():
            output = gr.Textbox(label="Medical Response", lines=12)
    
    gr.Markdown("### Example Questions")
    gr.Examples(examples=examples, inputs=question_input)
    
    submit_btn.click(generate_response, inputs=[question_input, max_tokens, temperature], outputs=output)
    question_input.submit(generate_response, inputs=[question_input, max_tokens, temperature], outputs=output)
    clear_btn.click(lambda: ("", ""), outputs=[question_input, output])
    
    gr.HTML("""
    <div style="text-align: center; padding: 20px; color: #64748b; font-size: 0.875rem;">
        <p>Model: TinyLlama-1.1B fine-tuned with LoRA on MedQuAD dataset</p>
        <p>Built with Transformers, PEFT, and Gradio</p>
    </div>
    """)

demo.launch()
