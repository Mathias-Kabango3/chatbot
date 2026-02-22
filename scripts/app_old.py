"""
🏥 Medical QA Assistant - Gradio Web Application
================================================

A production-ready Gradio application for medical question-answering
powered by a fine-tuned TinyLlama model with LoRA adapters.

Usage:
    python app.py

For deployment:
    - Hugging Face Spaces: Upload this file with requirements.txt
    - Local: Run `python app.py` and access http://localhost:7860
"""

import os
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model configuration
BASE_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Path to your LoRA adapters - check multiple locations
ADAPTER_PATHS = [
    "./medqa_tinyllama_final",  # Default training output
    "./output",                  # Alternative output folder
    ".",                         # Current directory (if adapter_config.json is in root)
]

# Find the first valid adapter path (must have both adapter_config.json AND adapter weights)
import os
ADAPTER_PATH = None
for path in ADAPTER_PATHS:
    adapter_config = os.path.join(path, "adapter_config.json")
    adapter_weights_safetensors = os.path.join(path, "adapter_model.safetensors")
    adapter_weights_bin = os.path.join(path, "adapter_model.bin")
    # Only use this path if it has config AND weights
    if os.path.exists(adapter_config) and (os.path.exists(adapter_weights_safetensors) or os.path.exists(adapter_weights_bin)):
        ADAPTER_PATH = path
        break

# ADAPTER_PATH remains None if no valid adapters found - app will use base model only

# Generation defaults
DEFAULT_MAX_TOKENS = 256
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 50

# App configuration
APP_TITLE = "🏥 Medical QA Assistant"
APP_DESCRIPTION = """
### AI-Powered Medical Question Answering

This assistant is powered by a **fine-tuned TinyLlama model** trained on the MedQuAD medical dataset.
Ask any medical question and get informative, accurate responses.

**Features:**
- 🔬 Trained on medical literature
- ⚡ Fast inference
- 🎯 Focused medical responses
"""

# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model():
    """Load the fine-tuned model with LoRA adapters."""
    print("=" * 60)
    print("🔄 Loading Medical QA Model...")
    print("=" * 60)
    
    # Check for GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Configure quantization for memory efficiency
    if device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        quantization_config = bnb_config
    else:
        quantization_config = None
    
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_NAME,
        trust_remote_code=True
    )
    
    # NOTE: TinyLlama already has ChatML special tokens built-in
    # No need to add them - they're already in the vocabulary
    
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Load base model
    print("Loading base model...")
    if device == "cuda":
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            quantization_config=quantization_config,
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
    
    # NOTE: No need to resize embeddings - TinyLlama already has ChatML tokens
    
    # Load LoRA adapters if available
    if ADAPTER_PATH is not None and os.path.exists(ADAPTER_PATH):
        print(f"Loading LoRA adapters from {ADAPTER_PATH}...")
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        print("✅ Fine-tuned model loaded successfully!")
    else:
        print("⚠️ No LoRA adapters found.")
        print("ℹ️  To use fine-tuned model, train the model in the notebook first.")
        print("   Using base TinyLlama model (not fine-tuned on medical data)...")
        model = base_model
    
    # Set to evaluation mode
    model.eval()
    
    print("=" * 60)
    print("✅ Model ready for inference!")
    print("=" * 60)
    
    return model, tokenizer

# ============================================================================
# INFERENCE FUNCTION
# ============================================================================

def generate_medical_response(
    question: str,
    model,
    tokenizer,
    max_new_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    top_k: int = DEFAULT_TOP_K,
) -> str:
    """
    Generate a medical response for the given question.
    
    Args:
        question: The medical question to answer
        model: The loaded model
        tokenizer: The tokenizer
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (higher = more creative)
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter
    
    Returns:
        The generated response text
    """
    if not question.strip():
        return "Please enter a medical question."
    
    # Create messages in chat format
    messages = [
        {
            "role": "system", 
            "content": "You are a helpful medical assistant. Provide accurate, informative answers to medical questions. Always recommend consulting a healthcare professional for specific medical advice."
        },
        {
            "role": "user", 
            "content": question
        }
    ]
    
    # Use the tokenizer's built-in chat template
    try:
        prompt = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
    except Exception:
        # Fallback format
        system_msg = "You are a helpful medical assistant. Provide accurate, informative answers to medical questions."
        prompt = f"<|system|>\n{system_msg}</s>\n<|user|>\n{question}</s>\n<|assistant|>\n"
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = inputs.to(model.device)
    
    # Store input length to extract only new tokens
    input_length = inputs['input_ids'].shape[1]
    
    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,
        )
    
    # Decode only the NEW tokens (not the input)
    new_tokens = outputs[0][input_length:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    
    # Clean up the response
    response = response.strip()
    
    # Remove any leftover special token markers
    for marker in ['<|assistant|>', '<|user|>', '<|system|>', '</s>', '<s>']:
        response = response.replace(marker, '').strip()
    
    return response

# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def create_gradio_app(model, tokenizer):
    """Create and configure the Gradio application."""
    
    # Wrapper function for Gradio
    def chat_fn(question, max_tokens, temperature, top_p, top_k):
        response = generate_medical_response(
            question=question,
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
        )
        return response
    
    # Example questions
    examples = [
        ["What are the common symptoms of diabetes?"],
        ["How is high blood pressure treated?"],
        ["What causes heart disease?"],
        ["What are the side effects of ibuprofen?"],
        ["How is asthma diagnosed and managed?"],
        ["What are the symptoms of COVID-19?"],
        ["How can I prevent type 2 diabetes?"],
        ["What is the treatment for migraine headaches?"],
        ["What are the warning signs of a stroke?"],
        ["How does chemotherapy work?"],
    ]
    
    # Custom CSS for styling
    custom_css = """
    /* Main container */
    .gradio-container {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    
    /* Header styling */
    .app-header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        margin-bottom: 20px;
        color: white;
    }
    
    /* Disclaimer box */
    .disclaimer-box {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        border-left: 4px solid #ff9800;
        padding: 15px;
        border-radius: 8px;
        margin: 15px 0;
    }
    
    /* Input/Output boxes */
    .input-box textarea, .output-box textarea {
        border-radius: 10px !important;
        border: 2px solid #e0e0e0 !important;
    }
    
    .input-box textarea:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1) !important;
    }
    
    /* Submit button */
    .submit-btn {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border: none !important;
        font-weight: 600 !important;
        padding: 12px 24px !important;
        border-radius: 8px !important;
        transition: transform 0.2s, box-shadow 0.2s !important;
    }
    
    .submit-btn:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4) !important;
    }
    
    /* Clear button */
    .clear-btn {
        background-color: #f5f5f5 !important;
        border: 1px solid #e0e0e0 !important;
        color: #666 !important;
    }
    
    /* Examples section */
    .examples-section {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        margin-top: 20px;
    }
    
    /* Settings accordion */
    .settings-accordion {
        background-color: #f8f9fa !important;
        border-radius: 8px !important;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        color: #666;
        font-size: 14px;
        border-top: 1px solid #eee;
        margin-top: 30px;
    }
    """
    
    # Build the interface
    with gr.Blocks(
        title=APP_TITLE,
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="purple",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Inter"),
        ),
        css=custom_css,
    ) as app:
        
        # Header
        gr.HTML("""
        <div class="app-header">
            <h1 style="margin: 0; font-size: 2.5em;">🏥 Medical QA Assistant</h1>
            <p style="margin: 10px 0 0 0; opacity: 0.9; font-size: 1.1em;">
                AI-Powered Medical Question Answering
            </p>
        </div>
        """)
        
        # Description
        gr.Markdown("""
        Welcome to the **Medical QA Assistant**! This AI is powered by a fine-tuned language model 
        trained on medical literature. Ask any health-related question and receive informative responses.
        """)
        
        # Disclaimer
        gr.HTML("""
        <div class="disclaimer-box">
            <strong>⚠️ Important Medical Disclaimer</strong><br><br>
            This AI assistant is for <strong>educational and informational purposes only</strong>. 
            It is NOT a substitute for professional medical advice, diagnosis, or treatment. 
            Always seek the advice of a qualified healthcare provider with any questions you may 
            have regarding a medical condition. Never disregard professional medical advice or 
            delay seeking it because of information from this assistant.
        </div>
        """)
        
        # Main content
        with gr.Row(equal_height=True):
            # Left column - Input
            with gr.Column(scale=1):
                question_input = gr.Textbox(
                    label="🔍 Your Medical Question",
                    placeholder="Enter your medical question here...\n\nExamples:\n• What are the symptoms of diabetes?\n• How is high blood pressure treated?\n• What causes migraines?",
                    lines=6,
                    max_lines=10,
                    elem_classes=["input-box"],
                )
                
                # Advanced settings
                with gr.Accordion("⚙️ Advanced Settings", open=False, elem_classes=["settings-accordion"]):
                    with gr.Row():
                        max_tokens_slider = gr.Slider(
                            minimum=50,
                            maximum=512,
                            value=DEFAULT_MAX_TOKENS,
                            step=50,
                            label="Max Response Length",
                            info="Maximum number of tokens to generate",
                        )
                        temperature_slider = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=DEFAULT_TEMPERATURE,
                            step=0.1,
                            label="Temperature",
                            info="Higher = more creative, Lower = more focused",
                        )
                    with gr.Row():
                        top_p_slider = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=DEFAULT_TOP_P,
                            step=0.05,
                            label="Top-P (Nucleus Sampling)",
                            info="Controls diversity of responses",
                        )
                        top_k_slider = gr.Slider(
                            minimum=10,
                            maximum=100,
                            value=DEFAULT_TOP_K,
                            step=10,
                            label="Top-K",
                            info="Limits vocabulary for each token",
                        )
                
                # Buttons
                with gr.Row():
                    submit_btn = gr.Button(
                        "🔎 Get Answer",
                        variant="primary",
                        size="lg",
                        elem_classes=["submit-btn"],
                    )
                    clear_btn = gr.Button(
                        "🗑️ Clear",
                        variant="secondary",
                        size="lg",
                        elem_classes=["clear-btn"],
                    )
            
            # Right column - Output
            with gr.Column(scale=1):
                response_output = gr.Textbox(
                    label="📋 Medical Response",
                    placeholder="Your answer will appear here...",
                    lines=15,
                    max_lines=20,
                    elem_classes=["output-box"],
                )
        
        # Examples section
        gr.Markdown("### 💡 Example Questions")
        gr.Markdown("*Click any example to try it:*")
        gr.Examples(
            examples=examples,
            inputs=question_input,
            label="",
            examples_per_page=5,
        )
        
        # Event handlers
        submit_btn.click(
            fn=chat_fn,
            inputs=[question_input, max_tokens_slider, temperature_slider, top_p_slider, top_k_slider],
            outputs=response_output,
        )
        
        question_input.submit(
            fn=chat_fn,
            inputs=[question_input, max_tokens_slider, temperature_slider, top_p_slider, top_k_slider],
            outputs=response_output,
        )
        
        clear_btn.click(
            fn=lambda: ("", ""),
            inputs=[],
            outputs=[question_input, response_output],
        )
        
        # Footer
        gr.HTML("""
        <div class="footer">
            <p><strong>Model:</strong> TinyLlama-1.1B-Chat fine-tuned with LoRA on MedQuAD dataset</p>
            <p>Built with 🤗 Transformers, PEFT, and Gradio</p>
            <p style="opacity: 0.7; font-size: 12px;">
                This is an AI research project. Always consult healthcare professionals for medical decisions.
            </p>
        </div>
        """)
    
    return app

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main function to run the application."""
    print("\n" + "=" * 60)
    print("🏥 MEDICAL QA ASSISTANT - STARTING...")
    print("=" * 60 + "\n")
    
    # Load model
    model, tokenizer = load_model()
    
    # Create Gradio app
    app = create_gradio_app(model, tokenizer)
    
    # Launch the app
    print("\n" + "=" * 60)
    print("🚀 LAUNCHING APPLICATION...")
    print("=" * 60)
    print("\nThe app will be available at:")
    print("  • Local:  http://localhost:7860")
    print("  • Public: A shareable link will be generated\n")
    
    app.launch(
        server_name="0.0.0.0",  # Allow external connections
        server_port=7860,
        share=True,            # Create public shareable link
    )

if __name__ == "__main__":
    main()
