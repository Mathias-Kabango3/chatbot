"""
Inference Module for Medical QA Assistant
==========================================

Handles text generation with the fine-tuned model.
"""

import torch
from typing import Optional


def generate_response(
    model,
    tokenizer,
    question: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
) -> str:
    """
    Generate a medical response for the given question.
    
    Args:
        model: The loaded model
        tokenizer: The tokenizer
        question: The medical question to answer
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
