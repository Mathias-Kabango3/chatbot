"""
Medical QA Assistant - Source Package
=====================================

This package contains the core modules for the Medical QA Assistant.
"""

from .model_loader import load_model
from .inference import generate_response
from .health_filter import filter_question, is_health_related

__all__ = [
    "load_model",
    "generate_response", 
    "filter_question",
    "is_health_related",
]
