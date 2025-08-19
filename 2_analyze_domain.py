# Filename: 2_analyze_domain.py
import h2o
import numpy as np
import shap
import argparse
import os
from h2o import H2OFrame
import json
import asyncio
import aiohttp
import zipfile
import tempfile
import shutil
import math

# Initialize H2O
h2o.init()

def load_mojo(path):
    """Loads a MOJO model, handling both GLM and non-GLM types."""
    temp_dir = None
    try:
        with zipfile.ZipFile(path, 'r') as z:
            if 'model.ini' in z.namelist():
                return h2o.import_mojo(path)
            else:
                temp_dir = tempfile.mkdtemp()
                z.extractall(temp_dir)
                model_file_path = os.path.join(temp_dir, z.namelist()[0])
                return h2o.load_model(model_file_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load MOJO model from {path}: {e}")
    finally:
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

try:
    model = load_mojo("model/DGA_Leader.zip")
    print(f"✓ Successfully loaded model: {model.model_id}")
except Exception as e:
    raise RuntimeError(f"Failed to load MOJO model: {e}")

def calculate_entropy(domain):
    """Calculate the entropy of a domain name"""
    prob = [float(domain.count(c)) / len(domain) for c in set(domain)]
    entropy = -sum([p * math.log(p, 2) for p in prob])
    return entropy

def generate_shap_explanation(h2o_model, data_frame, features_list):
    """Generate SHAP explanation for a single prediction"""
    background = h2o.H2OFrame([[0, 0]], column_names=["length", "entropy"])
    
    if not isinstance(h2o_model, h2o.estimators.glm.H2OGeneralizedLinearEstimator):
        explainer = shap.TreeExplainer(h2o_model, background)
        shap_values = explainer.shap_values(data_frame.as_data_frame(use_pandas=True))
        
        explanation = []
        for i, feature in enumerate(features_list):
            contribution = shap_values[0][i]
            direction = "towards 'dga'" if contribution > 0 else "towards 'legit'"
            explanation.append(f"- The '{feature}' value of {data_frame[0, i]} (which pushed the prediction {direction})")
        
        return explanation
    else:
        return ["SHAP explanations are not supported for this model type."]

async def generate_playbook(xai_findings, api_key):
    """Generate incident response playbook using Gemini API"""
    prompt = f"""
    As a senior cybersecurity analyst, create an incident response playbook based on the following DGA detection findings:
    {xai_findings}
    The playbook should include:
    1. Immediate containment actions
    2. Investigation steps
    3. Recommended long-term mitigations
    4. Communication plan
    Format the response as a clear, numbered list with priority indicators (High/Medium/Low).
    """
    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key={api_key}"
    payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(api_url, json=payload) as response:
                result = await response.json()
                return result['candidates'][0]['content']['parts'][0]['text'] if response.status == 200 else f"Error: {result}"
    except Exception as e:
        return f"API Error: {str(e)}"

async def main(domain):
    length = len(domain)
    entropy = calculate_entropy(domain)
    
    data = H2OFrame([[length, entropy]], column_names=["length", "entropy"])
    
    prediction = model.predict(data)
    pred_label = prediction[0, "predict"]
    
    # Check if the 'p1' column exists before trying to access it
    if "p1" in prediction.col_names:
        pred_prob = prediction[0, "p1"]
    elif "p0" in prediction.col_names:
        # If 'p1' doesn't exist, we might be able to get it from 'p0'
        # assuming it's a binary classifier.
        pred_prob = 1.0 - prediction[0, "p0"]
    else:
        pred_prob = -1
    
    print(f"Domain: {domain}")
    print(f"Prediction: {pred_label} (confidence: {pred_prob*100:.1f}%)")
    
    if pred_label == "dga":
        shap_explanation = generate_shap_explanation(model, data, ["length", "entropy"])
        
        xai_findings = f"""
        - Alert: Potential DGA domain detected.
        - Domain: '{domain}'
        - AI Model Confidence: {pred_prob*100:.1f}%
        - Model Explanation (from SHAP):
        """ + "\n  ".join(shap_explanation)
        
        print("\nModel Explanation:")
        print(xai_findings)
        
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            print("\nWarning: GOOGLE_API_KEY environment variable not set. Skipping playbook generation.")
            return
            
        print("\nGenerating incident response playbook...")
        playbook = await generate_playbook(xai_findings, api_key)
        print("\n=== Incident Response Playbook ===")
        print(playbook)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DGA Domain Analyzer")
    parser.add_argument("--domain", required=True, help="Domain to analyze")
    args = parser.parse_args()
    
    asyncio.run(main(args.domain))
    h2o.cluster().shutdown()