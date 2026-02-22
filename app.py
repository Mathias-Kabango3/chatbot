"""
Medical QA Assistant - Gradio Web Application
==============================================

A production-ready Gradio application for medical question-answering
powered by a fine-tuned TinyLlama model with LoRA adapters.

Features:
- Clean, accessible UI with high contrast colors
- Health topic filtering (only answers medical questions)
- Adjustable generation parameters

Usage:
    python app.py

For deployment:
    - Hugging Face Spaces: Upload this file with requirements.txt
    - Local: Run `python app.py` and access http://localhost:7860
"""

import os
import sys
import warnings

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

import gradio as gr

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Import local modules
from src.model_loader import load_model
from src.inference import generate_response
from src.health_filter import filter_question

# ============================================================================
# CONFIGURATION
# ============================================================================

APP_TITLE = "Medical QA Assistant"
DEFAULT_MAX_TOKENS = 256
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 50

# Medical disclaimer
DISCLAIMER_TEXT = """
IMPORTANT MEDICAL DISCLAIMER

This AI assistant is for educational and informational purposes only.
It is NOT a substitute for professional medical advice, diagnosis, or treatment.
Always seek the advice of a qualified healthcare provider with any questions
you may have regarding a medical condition. Never disregard professional medical
advice or delay seeking it because of information from this assistant.
"""

# ============================================================================
# GRADIO APPLICATION
# ============================================================================

def create_app(model, tokenizer):
    """Create and configure the Gradio application."""
    
    def chat_fn(question, max_tokens, temperature, top_p, top_k):
        """Process user question and generate response."""
        
        # Filter for health-related questions
        should_process, rejection_message = filter_question(question)
        
        if not should_process:
            return rejection_message
        
        # Generate response for health-related questions
        response = generate_response(
            model=model,
            tokenizer=tokenizer,
            question=question,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
        )
        
        # Add disclaimer
        response += "\n\n---\nDisclaimer: This is AI-generated information. Always consult a healthcare professional for medical advice."
        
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
    
    # Custom CSS for clean, accessible styling
    custom_css = """
    /* Main container */
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
        max-width: 1200px !important;
        margin: 0 auto !important;
    }
    
    /* Header styling */
    .app-header {
        text-align: center;
        padding: 24px;
        background: #1a365d;
        border-radius: 8px;
        margin-bottom: 24px;
    }
    
    .app-header h1 {
        color: #ffffff;
        margin: 0;
        font-size: 2rem;
        font-weight: 600;
    }
    
    .app-header p {
        color: #e2e8f0;
        margin: 8px 0 0 0;
        font-size: 1rem;
    }
    
    /* Disclaimer box */
    .disclaimer-box {
        background-color: #fffbeb;
        border: 2px solid #d97706;
        border-left: 6px solid #d97706;
        padding: 16px 20px;
        border-radius: 6px;
        margin: 16px 0;
        color: #92400e;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    
    .disclaimer-box strong {
        color: #78350f;
        display: block;
        margin-bottom: 8px;
        font-size: 1rem;
    }
    
    /* Input/Output boxes */
    .input-section label, .output-section label {
        font-weight: 600 !important;
        color: #1e293b !important;
        font-size: 1rem !important;
    }
    
    textarea {
        border-radius: 6px !important;
        border: 2px solid #cbd5e1 !important;
        font-size: 1rem !important;
        color: #1e293b !important;
        background-color: #ffffff !important;
    }
    
    textarea:focus {
        border-color: #2563eb !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.2) !important;
    }
    
    textarea::placeholder {
        color: #64748b !important;
    }
    
    /* Submit button */
    .primary-btn {
        background: #2563eb !important;
        border: none !important;
        font-weight: 600 !important;
        padding: 12px 32px !important;
        border-radius: 6px !important;
        color: #ffffff !important;
        font-size: 1rem !important;
        transition: background 0.2s !important;
    }
    
    .primary-btn:hover {
        background: #1d4ed8 !important;
    }
    
    /* Clear button */
    .secondary-btn {
        background-color: #f1f5f9 !important;
        border: 2px solid #cbd5e1 !important;
        color: #475569 !important;
        font-weight: 600 !important;
        padding: 12px 32px !important;
        border-radius: 6px !important;
        font-size: 1rem !important;
    }
    
    .secondary-btn:hover {
        background-color: #e2e8f0 !important;
        border-color: #94a3b8 !important;
    }
    
    /* Settings accordion */
    .settings-section {
        background-color: #f8fafc !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 6px !important;
        margin-top: 16px !important;
    }
    
    .settings-section .label-wrap {
        color: #334155 !important;
        font-weight: 600 !important;
    }
    
    /* Sliders */
    .settings-section input[type="range"] {
        accent-color: #2563eb !important;
    }
    
    .settings-section .wrap label {
        color: #475569 !important;
        font-weight: 500 !important;
    }
    
    /* Examples section */
    .examples-section {
        margin-top: 24px;
        padding: 16px;
        background-color: #f8fafc;
        border-radius: 6px;
        border: 1px solid #e2e8f0;
    }
    
    .examples-section h3 {
        color: #1e293b;
        margin-bottom: 12px;
        font-size: 1.1rem;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        color: #64748b;
        font-size: 0.875rem;
        border-top: 1px solid #e2e8f0;
        margin-top: 32px;
    }
    
    .footer p {
        margin: 4px 0;
    }
    
    /* Response output styling */
    .output-section textarea {
        background-color: #f8fafc !important;
    }
    """
    
    # Build the interface
    with gr.Blocks(
        title=APP_TITLE,
        theme=gr.themes.Base(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="slate",
            font=("Segoe UI", "sans-serif"),
        ),
        css=custom_css,
    ) as app:
        
        # Header
        gr.HTML("""
        <div class="app-header">
            <h1>Medical QA Assistant</h1>
            <p>AI-Powered Medical Question Answering</p>
        </div>
        """)
        
        # Description
        gr.Markdown("""
        Welcome to the **Medical QA Assistant**. This AI is powered by a fine-tuned language model 
        trained on medical literature. Ask any health-related question and receive informative responses.
        
        **Note:** This assistant only answers health and medical questions. Off-topic questions will be politely declined.
        """)
        
        # Disclaimer
        gr.HTML(f"""
        <div class="disclaimer-box">
            <strong>Important Medical Disclaimer</strong>
            This AI assistant is for educational and informational purposes only. 
            It is NOT a substitute for professional medical advice, diagnosis, or treatment. 
            Always seek the advice of a qualified healthcare provider with any questions you may 
            have regarding a medical condition.
        </div>
        """)
        
        # Main content
        with gr.Row(equal_height=True):
            # Left column - Input
            with gr.Column(scale=1, elem_classes=["input-section"]):
                question_input = gr.Textbox(
                    label="Your Medical Question",
                    placeholder="Enter your medical question here...\n\nExamples:\n- What are the symptoms of diabetes?\n- How is high blood pressure treated?\n- What causes migraines?",
                    lines=6,
                    max_lines=10,
                )
                
                # Advanced settings
                with gr.Accordion("Advanced Settings", open=False, elem_classes=["settings-section"]):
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
                        "Get Answer",
                        variant="primary",
                        size="lg",
                        elem_classes=["primary-btn"],
                    )
                    clear_btn = gr.Button(
                        "Clear",
                        variant="secondary",
                        size="lg",
                        elem_classes=["secondary-btn"],
                    )
            
            # Right column - Output
            with gr.Column(scale=1, elem_classes=["output-section"]):
                response_output = gr.Textbox(
                    label="Medical Response",
                    placeholder="Your answer will appear here...",
                    lines=15,
                    max_lines=20,
                )
        
        # Examples section
        gr.Markdown("### Example Questions")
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
            <p>Built with Transformers, PEFT, and Gradio</p>
            <p>This is an AI research project. Always consult healthcare professionals for medical decisions.</p>
        </div>
        """)
    
    return app


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main function to run the application."""
    print("\n" + "=" * 60)
    print("MEDICAL QA ASSISTANT - STARTING...")
    print("=" * 60 + "\n")
    
    # Load model
    model, tokenizer = load_model()
    
    # Create Gradio app
    app = create_app(model, tokenizer)
    
    # Launch the app
    print("\n" + "=" * 60)
    print("LAUNCHING APPLICATION...")
    print("=" * 60)
    print("\nThe app will be available at:")
    print("  - Local:  http://localhost:7860")
    print("  - Public: A shareable link will be generated\n")
    
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
    )


if __name__ == "__main__":
    main()
