"""
Health Topic Filter Module
==========================

Filters and validates questions to ensure they are health/medical related.
Redirects off-topic questions with a polite response.
"""

import re
from typing import Tuple

# Health-related keywords and patterns
HEALTH_KEYWORDS = {
    # Medical conditions
    "disease", "condition", "disorder", "syndrome", "illness", "sickness",
    "infection", "inflammation", "cancer", "tumor", "diabetes", "hypertension",
    "asthma", "arthritis", "alzheimer", "parkinson", "depression", "anxiety",
    "stroke", "heart attack", "covid", "flu", "cold", "fever", "pain",
    
    # Body parts and systems
    "heart", "lung", "liver", "kidney", "brain", "stomach", "intestine",
    "blood", "bone", "muscle", "nerve", "skin", "eye", "ear", "throat",
    "respiratory", "cardiovascular", "digestive", "nervous", "immune",
    "circulatory", "endocrine", "lymphatic",
    
    # Symptoms
    "symptom", "pain", "ache", "fever", "cough", "fatigue", "nausea",
    "vomiting", "diarrhea", "headache", "dizziness", "swelling", "rash",
    "bleeding", "numbness", "tingling", "weakness", "shortness of breath",
    
    # Medical procedures and treatments
    "treatment", "therapy", "medication", "medicine", "drug", "vaccine",
    "surgery", "operation", "diagnosis", "prognosis", "prevention",
    "cure", "remedy", "prescription", "dosage", "side effect",
    "chemotherapy", "radiation", "transplant", "biopsy", "scan", "mri", "ct",
    
    # Healthcare terms
    "doctor", "physician", "nurse", "hospital", "clinic", "emergency",
    "patient", "medical", "health", "healthcare", "clinical", "therapeutic",
    "pharmaceutical", "pathology", "radiology", "cardiology", "oncology",
    "neurology", "dermatology", "pediatric", "geriatric",
    
    # Health and wellness
    "nutrition", "diet", "exercise", "fitness", "wellness", "mental health",
    "vitamin", "mineral", "supplement", "calorie", "protein", "cholesterol",
    "blood pressure", "blood sugar", "bmi", "weight loss", "obesity",
    
    # Specific medications (common ones)
    "aspirin", "ibuprofen", "acetaminophen", "paracetamol", "antibiotic",
    "insulin", "metformin", "statin", "antidepressant", "painkiller",
}

# Non-health topics to explicitly reject
OFF_TOPIC_PATTERNS = [
    r"\b(capital|country|city|geography|population|president|prime minister)\b",
    r"\b(cook|recipe|ingredient|bake|fry|boil)\b",
    r"\b(movie|film|actor|actress|celebrity|music|song|singer)\b",
    r"\b(sports|football|basketball|soccer|tennis|cricket)\b",
    r"\b(programming|code|software|computer|algorithm|javascript|python)\b",
    r"\b(math|equation|calculate|algebra|geometry|calculus)\b",
    r"\b(history|war|battle|ancient|medieval|century)\b",
    r"\b(weather|climate|temperature|rain|snow|sunny)\b",
    r"\b(travel|vacation|hotel|flight|tourism)\b",
    r"\b(fashion|clothes|dress|shoes|style)\b",
    r"\b(money|invest|stock|crypto|bitcoin|trading)\b",
    r"\b(politics|election|vote|government|law|legal)\b",
]

# Polite rejection message for off-topic questions
OFF_TOPIC_RESPONSE = """I'm a Medical QA Assistant specialized in health and medical topics only.

I can help you with questions about:
  - Diseases, conditions, and symptoms
  - Treatments, medications, and therapies
  - Preventive care and wellness
  - Medical procedures and diagnostics
  - Nutrition and healthy lifestyle

Please ask a health-related question, and I'll be happy to assist you.

Note: Always consult a healthcare professional for personalized medical advice."""


def is_health_related(question: str) -> Tuple[bool, float]:
    """
    Check if a question is health/medical related.
    
    Args:
        question: The user's question
        
    Returns:
        tuple: (is_health_related: bool, confidence: float)
    """
    question_lower = question.lower()
    
    # Count health keyword matches
    health_matches = 0
    for keyword in HEALTH_KEYWORDS:
        if keyword in question_lower:
            health_matches += 1
    
    # Check for off-topic patterns
    off_topic_matches = 0
    for pattern in OFF_TOPIC_PATTERNS:
        if re.search(pattern, question_lower, re.IGNORECASE):
            off_topic_matches += 1
    
    # Calculate confidence score
    # Positive score for health keywords, negative for off-topic
    score = health_matches - (off_topic_matches * 2)
    
    # Determine if health-related
    # Need at least 1 health keyword and score >= 0
    is_health = health_matches >= 1 and score >= 0
    
    # If no strong signal either way, be permissive for ambiguous questions
    if health_matches == 0 and off_topic_matches == 0:
        # Check for question words that might indicate health context
        health_question_patterns = [
            r"\b(what is|what are|how to treat|how to prevent|causes of|symptoms of)\b",
            r"\b(diagnosed|treatment for|cure for|medication for)\b",
            r"\b(is it safe|should i|can i take)\b",
        ]
        for pattern in health_question_patterns:
            if re.search(pattern, question_lower):
                # Ambiguous - allow it through with low confidence
                return True, 0.3
        
        # Default to off-topic for completely unrelated questions
        is_health = False
    
    confidence = min(1.0, max(0.0, (health_matches / 3)))
    
    return is_health, confidence


def filter_question(question: str) -> Tuple[bool, str]:
    """
    Filter a question and return whether to process it.
    
    Args:
        question: The user's question
        
    Returns:
        tuple: (should_process: bool, message: str)
            - If should_process is True, message is empty
            - If should_process is False, message contains the rejection response
    """
    if not question or not question.strip():
        return False, "Please enter a medical question."
    
    is_health, confidence = is_health_related(question)
    
    if is_health:
        return True, ""
    else:
        return False, OFF_TOPIC_RESPONSE


# Test function
if __name__ == "__main__":
    test_questions = [
        "What are the symptoms of diabetes?",
        "How is high blood pressure treated?",
        "What is the capital of France?",
        "How do I cook pasta?",
        "What causes headaches?",
        "Who won the last World Cup?",
        "What are the side effects of ibuprofen?",
        "Tell me about heart disease",
    ]
    
    print("Testing Health Topic Filter")
    print("=" * 60)
    
    for q in test_questions:
        should_process, message = filter_question(q)
        status = "HEALTH" if should_process else "OFF-TOPIC"
        print(f"[{status}] {q}")
