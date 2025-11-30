# gemini_utils.py
# Gemini AI integration for plant disease explanations and recommendations

import os
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

def get_gemini_api_key() -> Optional[str]:
    """Get Gemini API key from environment."""
    # Load from .env file if python-dotenv is available
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    # Try environment variable first
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key

    # Try Streamlit secrets
    try:
        import streamlit as st
        if hasattr(st, 'secrets') and "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except:
        pass

    logger.warning("GEMINI_API_KEY not found in environment. Set it in .env file.")
    return None


def is_gemini_available() -> bool:
    """Check if Gemini API is available."""
    try:
        import google.generativeai as genai
        return True
    except ImportError:
        return False


# Disease information database for context
DISEASE_INFO = {
    "Pepper__bell___Bacterial_spot": {
        "name": "Bacterial Spot",
        "plant": "Bell Pepper",
        "pathogen": "Xanthomonas campestris pv. vesicatoria",
        "severity": "Moderate to High"
    },
    "Pepper__bell___healthy": {
        "name": "Healthy",
        "plant": "Bell Pepper",
        "pathogen": None,
        "severity": "None"
    },
    "Potato___Early_blight": {
        "name": "Early Blight",
        "plant": "Potato",
        "pathogen": "Alternaria solani",
        "severity": "Moderate"
    },
    "Potato___Late_blight": {
        "name": "Late Blight",
        "plant": "Potato",
        "pathogen": "Phytophthora infestans",
        "severity": "High - Can destroy entire crops"
    },
    "Potato___healthy": {
        "name": "Healthy",
        "plant": "Potato",
        "pathogen": None,
        "severity": "None"
    },
    "Tomato_Bacterial_spot": {
        "name": "Bacterial Spot",
        "plant": "Tomato",
        "pathogen": "Xanthomonas species",
        "severity": "Moderate"
    },
    "Tomato_Early_blight": {
        "name": "Early Blight",
        "plant": "Tomato",
        "pathogen": "Alternaria solani",
        "severity": "Moderate"
    },
    "Tomato_Late_blight": {
        "name": "Late Blight",
        "plant": "Tomato",
        "pathogen": "Phytophthora infestans",
        "severity": "High"
    },
    "Tomato_Leaf_Mold": {
        "name": "Leaf Mold",
        "plant": "Tomato",
        "pathogen": "Passalora fulva",
        "severity": "Moderate"
    },
    "Tomato_Septoria_leaf_spot": {
        "name": "Septoria Leaf Spot",
        "plant": "Tomato",
        "pathogen": "Septoria lycopersici",
        "severity": "Moderate"
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "name": "Spider Mites",
        "plant": "Tomato",
        "pathogen": "Tetranychus urticae (pest)",
        "severity": "Moderate to High"
    },
    "Tomato__Target_Spot": {
        "name": "Target Spot",
        "plant": "Tomato",
        "pathogen": "Corynespora cassiicola",
        "severity": "Moderate"
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "name": "Yellow Leaf Curl Virus",
        "plant": "Tomato",
        "pathogen": "TYLCV (transmitted by whiteflies)",
        "severity": "High"
    },
    "Tomato__Tomato_mosaic_virus": {
        "name": "Mosaic Virus",
        "plant": "Tomato",
        "pathogen": "ToMV (Tomato Mosaic Virus)",
        "severity": "Moderate to High"
    },
    "Tomato_healthy": {
        "name": "Healthy",
        "plant": "Tomato",
        "pathogen": None,
        "severity": "None"
    }
}


class PlantDiseaseExplainer:
    """Generate AI-powered explanations for plant disease predictions."""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Gemini explainer.

        Args:
            api_key: Gemini API key (uses default if not provided)
        """
        self.api_key = api_key or get_gemini_api_key()
        self.model = None
        self.initialized = False

    def initialize(self) -> bool:
        """Initialize the Gemini model."""
        if self.initialized:
            return True

        try:
            import google.generativeai as genai

            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-2.0-flash')
            self.initialized = True
            logger.info("Gemini AI initialized successfully")
            return True

        except ImportError:
            logger.error("google-generativeai not installed. Run: pip install google-generativeai")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize Gemini: {e}")
            return False

    def generate_explanation(
        self,
        disease_class: str,
        confidence: float,
        top_predictions: Optional[list] = None
    ) -> Dict[str, Any]:
        """
        Generate AI explanation for a plant disease prediction.

        Args:
            disease_class: The predicted disease class name
            confidence: Confidence score (0-1)
            top_predictions: Optional list of top prediction dictionaries

        Returns:
            Dictionary with explanation, treatment, and prevention info
        """
        if not self.initialize():
            return {
                "error": "Gemini AI not available",
                "explanation": None
            }

        # Get disease info
        disease_info = DISEASE_INFO.get(disease_class, {})
        disease_name = disease_info.get("name", disease_class)
        plant_name = disease_info.get("plant", "Plant")
        pathogen = disease_info.get("pathogen", "Unknown")
        severity = disease_info.get("severity", "Unknown")

        is_healthy = "healthy" in disease_class.lower()

        if is_healthy:
            prompt = f"""You are a plant expert. A {plant_name} leaf is HEALTHY ({confidence:.0%} confidence).

Reply in max 50 words with this format:
✅ **Healthy {plant_name}**
[1 sentence summary]
💡 **Tips:** [2-3 short tips separated by •]"""

        else:
            prompt = f"""You are a plant expert. {plant_name} has {disease_name} ({confidence:.0%} confidence).

Reply in max 80 words with this exact format:
🔴 **{disease_name}**
[1 sentence what it is]

⚠️ **Symptoms:** [3 short symptoms separated by •]

💊 **Treatment:** [1-2 treatments, very brief]

🛡️ **Prevent:** [1-2 tips, very brief]

Be ultra-concise. No long sentences."""

        try:
            response = self.model.generate_content(prompt)

            return {
                "success": True,
                "explanation": response.text,
                "disease_class": disease_class,
                "disease_name": disease_name,
                "plant": plant_name,
                "pathogen": pathogen,
                "severity": severity,
                "confidence": confidence,
                "is_healthy": is_healthy
            }

        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return {
                "error": str(e),
                "explanation": None
            }

    def ask_question(self, question: str, disease_context: Optional[str] = None) -> Optional[str]:
        """
        Answer a question about plant diseases.

        Args:
            question: User's question
            disease_context: Optional disease context from recent prediction

        Returns:
            Answer string or None if failed
        """
        if not self.initialize():
            return None

        context = ""
        if disease_context:
            disease_info = DISEASE_INFO.get(disease_context, {})
            context = f"""
Context: The user recently analyzed a plant with {disease_info.get('name', disease_context)} on {disease_info.get('plant', 'a plant')}.
"""

        prompt = f"""You are an expert agricultural scientist specializing in plant diseases and crop health.
{context}
User Question: {question}

Provide a helpful, accurate, and practical answer in 2-4 sentences. Focus on actionable advice for farmers and gardeners. If you're not sure about something, say so."""

        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini Q&A error: {e}")
            return None

    def get_disease_comparison(self, disease1: str, disease2: str) -> Optional[str]:
        """
        Compare two diseases to help with differential diagnosis.

        Args:
            disease1: First disease class
            disease2: Second disease class

        Returns:
            Comparison text or None if failed
        """
        if not self.initialize():
            return None

        info1 = DISEASE_INFO.get(disease1, {"name": disease1})
        info2 = DISEASE_INFO.get(disease2, {"name": disease2})

        prompt = f"""Compare these two plant diseases for differential diagnosis:

Disease 1: {info1.get('name', disease1)} on {info1.get('plant', 'plant')}
Disease 2: {info2.get('name', disease2)} on {info2.get('plant', 'plant')}

In a brief comparison (max 100 words), explain:
1. Key visual differences between them
2. How to tell them apart
3. Why they might be confused

Be specific and practical."""

        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini comparison error: {e}")
            return None


# Global instance for caching
_plant_explainer = None


def get_plant_explainer() -> Optional[PlantDiseaseExplainer]:
    """Get cached plant disease explainer instance."""
    global _plant_explainer

    if _plant_explainer is None:
        _plant_explainer = PlantDiseaseExplainer()

    return _plant_explainer


def explain_disease(
    disease_class: str,
    confidence: float,
    top_predictions: Optional[list] = None
) -> Dict[str, Any]:
    """
    Convenience function to generate disease explanation.

    Args:
        disease_class: Predicted disease class
        confidence: Confidence score
        top_predictions: Optional top predictions list

    Returns:
        Explanation dictionary
    """
    explainer = get_plant_explainer()
    if explainer is None:
        return {"error": "Gemini not available", "explanation": None}

    return explainer.generate_explanation(disease_class, confidence, top_predictions)


def ask_plant_question(question: str, disease_context: Optional[str] = None) -> Optional[str]:
    """
    Convenience function to ask plant disease questions.

    Args:
        question: User's question
        disease_context: Optional recent disease context

    Returns:
        Answer string or None
    """
    explainer = get_plant_explainer()
    if explainer is None:
        return None

    return explainer.ask_question(question, disease_context)


# Test function
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("Plant Disease AI Explainer Test")
    print("=" * 40)
    print(f"Gemini available: {is_gemini_available()}")

    if is_gemini_available():
        # Test disease explanation
        result = explain_disease(
            disease_class="Tomato_Late_blight",
            confidence=0.95
        )

        if result.get("success"):
            print("\nGenerated Explanation:")
            print(result["explanation"])
        else:
            print(f"\nError: {result.get('error')}")

        # Test Q&A
        print("\n" + "=" * 40)
        answer = ask_plant_question(
            "How often should I spray fungicide for late blight?",
            disease_context="Tomato_Late_blight"
        )
        if answer:
            print(f"Q&A Answer: {answer}")
