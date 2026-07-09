import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
from ultralytics import YOLO
import io
import pandas as pd
import google.generativeai as genai
import time
import base64

# --- Page and Gemini Configuration ---
st.set_page_config(
    page_title="Chubb Damage Inspector AI",
    page_icon="https://upload.wikimedia.org/wikipedia/commons/thumb/a/a5/Chubb_Limited_Logo.svg/1280px-Chubb_Limited_Logo.svg.png",
    layout="wide"
)

# Configure the Gemini API
try:
    if "GEMINI_API_KEY" in st.secrets:
        genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    else:
        st.error("Gemini API key not found in secrets. Please add it.")
        st.stop()
except Exception as e:
    st.error(f"Failed to configure Gemini API: {e}")
    st.stop()

# --- Damage Severity Configuration ---
DAMAGE_SEVERITY_WEIGHTS = {
    'scratch': 2.5,
    'dent': 4.0,
    'crack': 5.5,
    'shattered_glass': 8.0,
    'broken': 9.0,
    'minor_damage': 2.0,
    'major_damage': 7.5,
    'bent': 4.5,
    'torn': 3.5,
    'default': 5.0
}

# Part-specific cost multipliers (relative to base labor cost)
PART_COST_MULTIPLIERS = {
    'windshield': 1.8,
    'door': 2.5,
    'hood': 2.2,
    'bumper': 1.5,
    'fender': 2.0,
    'mirror': 1.2,
    'headlight': 1.4,
    'taillight': 1.3,
    'roof': 2.8,
    'trunk': 2.0,
    'wheel': 1.6,
    'panel': 1.8,
    'default': 1.5
}

COST_BANDS = {
    'Low': {'range': (0, 50000), 'color': '#28a745', 'icon': '💚'},
    'Medium': {'range': (50001, 150000), 'color': '#ffc107', 'icon': '💛'},
    'High': {'range': (150001, 300000), 'color': '#fd7e14', 'icon': '🧡'},
    'Critical': {'range': (300001, float('inf')), 'color': '#dc3545', 'icon': '❤️'}
}

# --- Model Loading ---
@st.cache_resource
def load_yolo_model():
    """Load the YOLO model safely."""
    model_path = 'best.pt' if os.path.exists('best.pt') else 'last.pt'
    if not os.path.exists(model_path):
        st.error("YOLO model file ('best.pt' or 'last.pt') not found.")
        return None
    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading YOLO model: {e}")
        return None

@st.cache_resource
def load_gemini_model():
    """Load the Gemini Pro Vision model safely."""
    try:
        model = genai.GenerativeModel('gemini-2.0-flash-exp')
        return model
    except Exception as e:
        st.error(f"Error loading Gemini model: {e}")
        return None

# --- Vehicle and Cost Analysis Functions ---
def detect_image_tampering(image, gemini_model):
    """
    Analyze the image for signs of tampering, manipulation, or fraud.
    Returns tampering score and detailed analysis.
    """
    try:
        # Convert PIL Image to bytes
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()
        
        prompt = """
        As an expert forensic image analyst for insurance fraud detection, thoroughly analyze this image for any signs of tampering, manipulation, or fraud.
        
        Provide your analysis in the following JSON structure:
        
        {
            "tampering_score": 0-100 (0 = definitely authentic, 100 = definitely tampered),
            "confidence_level": "Low/Medium/High/Very High",
            "analysis": {
                "lighting_shadows": "Assessment of lighting consistency and shadow analysis",
                "compression_artifacts": "Analysis of JPEG compression patterns and artifacts",
                "noise_patterns": "Analysis of digital noise distribution",
                "color_consistency": "Color palette and gradient analysis",
                "perspective_geometry": "Geometric perspective and proportions analysis"
            },
            "red_flags": [
                "List specific suspicious elements found (if any)"
            ],
            "authentic_indicators": [
                "List elements that support authenticity (if any)"
            ],
            "detailed_explanation": "Comprehensive explanation of findings and reasoning",
            "fraud_risk_level": "Low/Medium/High/Critical",
            "recommendations": "Suggested next steps for verification"
        }
        
        Be thorough and look for:
        - Clone stamp or copy-paste artifacts
        - Inconsistent lighting or shadows
        - Edge anomalies or blurred boundaries
        - Unusual compression patterns
        - Mismatched noise levels in different regions
        - Color inconsistencies
        - Perspective distortions
        - Signs of AI-generated content
        - Digital manipulation traces
        
        If the image appears authentic, explain why. If suspicious, be specific about what raised concerns.
        """
        
        # Generate content with image
        response = gemini_model.generate_content([prompt, Image.open(io.BytesIO(img_byte_arr))])
        
        return response.text
        
    except Exception as e:
        return f"Error analyzing image tampering: {str(e)}"

def parse_tampering_analysis(gemini_response):
    """
    Parse Gemini's tampering analysis response.
    Returns a dictionary with tampering information.
    """
    try:
        import re
        import json
        
        # Try to extract JSON from response
        json_match = re.search(r'\{.*\}', gemini_response, re.DOTALL)
        if json_match:
            tampering_data = json.loads(json_match.group())
        else:
            # Fallback: create basic structure
            tampering_data = {
                'tampering_score': 0,
                'confidence_level': 'Low',
                'analysis': {},
                'red_flags': [],
                'authentic_indicators': [],
                'detailed_explanation': gemini_response[:500],
                'fraud_risk_level': 'Unknown',
                'recommendations': 'Manual review recommended'
            }
        
        # Ensure required fields exist
        required_fields = ['tampering_score', 'confidence_level', 'detailed_explanation']
        for field in required_fields:
            if field not in tampering_data:
                tampering_data[field] = 'Unknown' if field != 'tampering_score' else 0
        
        return tampering_data
        
    except Exception as e:
        st.warning(f"Could not parse tampering analysis: {e}")
        return {
            'tampering_score': 0,
            'confidence_level': 'Low',
            'analysis': {},
            'red_flags': [],
            'authentic_indicators': [],
            'detailed_explanation': 'Unable to parse response',
            'fraud_risk_level': 'Unknown',
            'recommendations': 'Manual review required'
        }

def identify_vehicle_and_parts(image, gemini_model):
    """
    Use Gemini Vision to identify vehicle make, model, year, and affected parts.
    Returns structured information for cost calculation.
    """
    try:
        # Convert PIL Image to bytes
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()
        
        prompt = """
        Analyze this vehicle damage image and provide detailed information in the following JSON-like structure:
        
        {
            "vehicle_make": "Brand name (e.g., Toyota, BMW, Honda)",
            "vehicle_model": "Specific model (e.g., Camry, 3 Series, Civic)",
            "vehicle_year": "Estimated year or range (e.g., 2018-2020)",
            "vehicle_segment": "One of: Economy, Mid-Range, Luxury, Premium Luxury",
            "affected_parts": [
                {
                    "part_name": "specific part (e.g., front bumper, driver door, windshield)",
                    "damage_severity": "minor/moderate/severe",
                    "estimated_part_cost": "estimated replacement cost in USD",
                    "labor_hours": "estimated labor hours for repair/replacement"
                }
            ],
            "overall_assessment": "Brief assessment of total damage",
            "repair_complexity": "simple/moderate/complex"
        }
        
        Be specific and realistic with cost estimates based on the vehicle segment and part type.
        If you cannot identify the exact model, provide your best estimate and note the uncertainty.
        Consider typical Indian market prices for parts and labor rates (₹600-2500/hour depending on vehicle segment).
        Provide part costs in Indian Rupees (₹).
        """
        
        # Generate content with image
        response = gemini_model.generate_content([prompt, Image.open(io.BytesIO(img_byte_arr))])
        
        return response.text
        
    except Exception as e:
        return f"Error analyzing vehicle: {str(e)}"

def parse_vehicle_info(gemini_response):
    """
    Parse Gemini's response and extract structured vehicle information.
    Returns a dictionary with vehicle details and part costs.
    """
    try:
        import re
        import json
        
        # Try to extract JSON from response
        json_match = re.search(r'\{.*\}', gemini_response, re.DOTALL)
        if json_match:
            vehicle_data = json.loads(json_match.group())
        else:
            # Fallback: parse manually
            vehicle_data = {
                'vehicle_make': 'Unknown',
                'vehicle_model': 'Unknown',
                'vehicle_year': 'Unknown',
                'vehicle_segment': 'Mid-Range',
                'affected_parts': [],
                'overall_assessment': gemini_response[:200],
                'repair_complexity': 'moderate'
            }
        
        # Ensure all required fields exist
        required_fields = ['vehicle_make', 'vehicle_model', 'vehicle_segment', 'affected_parts']
        for field in required_fields:
            if field not in vehicle_data:
                vehicle_data[field] = 'Unknown' if field != 'affected_parts' else []
        
        return vehicle_data
        
    except Exception as e:
        st.warning(f"Could not parse vehicle information: {e}")
        return {
            'vehicle_make': 'Unknown',
            'vehicle_model': 'Unknown', 
            'vehicle_segment': 'Mid-Range',
            'affected_parts': [],
            'overall_assessment': 'Unable to parse response',
            'repair_complexity': 'moderate'
        }

def calculate_damage_severity_index(detections_df, vehicle_info):
    """
    Calculate comprehensive Damage Severity Index (DSI) incorporating vehicle-specific data.
    
    Formula: DSI = Σ(Confidence × Severity_Weight × Quantity_Factor × Part_Multiplier)
    """
    if detections_df.empty:
        return {
            'dsi': 0,
            'confidence_score': 0,
            'breakdown': [],
            'total_detections': 0
        }
    
    # Count occurrences of each damage type
    damage_counts = detections_df['Damage Type'].value_counts().to_dict()
    
    # Calculate average part multiplier from all affected parts
    # This gives us a baseline multiplier for all damages
    affected_parts = vehicle_info.get('affected_parts', [])
    average_part_multiplier = 1.0
    
    if affected_parts:
        multipliers = []
        for part_info in affected_parts:
            part_name = part_info.get('part_name', '').lower()
            # Find the highest matching multiplier for this part
            matched_multiplier = PART_COST_MULTIPLIERS.get('default', 1.5)
            for part_key, multiplier_value in PART_COST_MULTIPLIERS.items():
                if part_key in part_name and part_key != 'default':
                    matched_multiplier = max(matched_multiplier, multiplier_value)
            multipliers.append(matched_multiplier)
        
        # Use average of all affected parts' multipliers
        average_part_multiplier = sum(multipliers) / len(multipliers) if multipliers else 1.0
    
    total_dsi = 0
    breakdown = []
    weighted_confidence_sum = 0
    total_weight = 0
    
    for idx, row in detections_df.iterrows():
        damage_type = row['Damage Type']
        confidence = float(row['Confidence'].strip('%')) / 100
        
        # Get severity weight
        severity_weight = DAMAGE_SEVERITY_WEIGHTS.get(
            damage_type.lower(), 
            DAMAGE_SEVERITY_WEIGHTS['default']
        )
        
        # Quantity factor: diminishing returns for multiple same damages
        count = damage_counts[damage_type]
        quantity_factor = 1.0 if count == 1 else (1.0 / np.sqrt(count))
        
        # Part multiplier: Use average multiplier from all affected parts
        # If there are multiple affected parts, this distributes the cost impact
        part_multiplier = average_part_multiplier
        
        # If we have severity info from Gemini, adjust multiplier based on damage severity
        if affected_parts:
            # Try to match damage type with part severity
            for part_info in affected_parts:
                part_severity = part_info.get('damage_severity', 'moderate').lower()
                # Adjust multiplier based on severity
                if part_severity == 'severe' and damage_type.lower() in ['broken', 'shattered_glass', 'major_damage']:
                    part_multiplier = min(part_multiplier * 1.2, 3.0)  # Cap at 3x
                elif part_severity == 'minor' and damage_type.lower() in ['scratch', 'minor_damage']:
                    part_multiplier = max(part_multiplier * 0.8, 1.0)  # Floor at 1x
        
        # Calculate individual DSI contribution
        individual_dsi = confidence * severity_weight * quantity_factor * part_multiplier
        total_dsi += individual_dsi
        
        # Track for confidence score calculation
        weighted_confidence_sum += confidence * severity_weight
        total_weight += severity_weight
        
        breakdown.append({
            'damage_type': damage_type,
            'confidence': confidence,
            'severity_weight': severity_weight,
            'quantity_factor': quantity_factor,
            'part_multiplier': round(part_multiplier, 2),
            'dsi_contribution': individual_dsi,
            'matched_parts': [p.get('part_name', 'Unknown') for p in affected_parts] if affected_parts else ['No specific part identified']
        })
    
    # Overall confidence score (weighted average)
    overall_confidence = (weighted_confidence_sum / total_weight * 100) if total_weight > 0 else 0
    
    return {
        'dsi': total_dsi,
        'confidence_score': overall_confidence,
        'breakdown': breakdown,
        'total_detections': len(detections_df),
        'average_part_multiplier': round(average_part_multiplier, 2)
    }

def estimate_claim_cost(dsi, vehicle_info):
    """
    Estimate claim cost based on DSI and vehicle-specific information.
    Incorporates actual part costs from Gemini analysis.
    """
    if dsi == 0:
        return 0, {}
    
    # Base labor rate depending on vehicle segment (in INR)
    segment = vehicle_info.get('vehicle_segment', 'Mid-Range')
    labor_rates = {
        'Economy': 600,
        'Mid-Range': 1000,
        'Luxury': 1800,
        'Premium Luxury': 2500
    }
    base_labor_rate = labor_rates.get(segment, 1000)
    
    # Calculate parts cost from Gemini analysis
    parts_total = 0
    labor_total = 0
    parts_breakdown = []
    
    for part_info in vehicle_info.get('affected_parts', []):
        try:
            # Convert cost to INR (multiply by 85 if in USD, or use as-is if already in INR)
            part_cost_str = str(part_info.get('estimated_part_cost', '0')).replace('$', '').replace(',', '').replace('₹', '').strip()
            part_cost = float(part_cost_str) if part_cost_str else 0
            
            # If cost seems to be in USD (< 10000), convert to INR
            if part_cost > 0 and part_cost < 10000:
                part_cost = part_cost * 85  # USD to INR conversion
            
            labor_hours = float(part_info.get('labor_hours', 2))
            labor_cost = labor_hours * base_labor_rate
            
            parts_total += part_cost
            labor_total += labor_cost
            
            parts_breakdown.append({
                'part': part_info.get('part_name', 'Unknown'),
                'part_cost': part_cost,
                'labor_hours': labor_hours,
                'labor_cost': labor_cost,
                'subtotal': part_cost + labor_cost
            })
        except:
            continue
    
    # If Gemini didn't provide parts info, use DSI-based estimation
    if parts_total == 0:
        base_amount = dsi * base_labor_rate * 0.5  # Reduced multiplier for more realistic costs
        
        # Add complexity multiplier for severe cases
        if dsi > 15:
            complexity_multiplier = 1 + (dsi - 15) * 0.05  # Reduced from 0.08
            base_amount *= complexity_multiplier
        
        # Vehicle segment multiplier
        segment_multipliers = {
            'Economy': 0.7,
            'Mid-Range': 1.0,
            'Luxury': 1.4,
            'Premium Luxury': 1.8
        }
        segment_mult = segment_multipliers.get(segment, 1.0)
        
        total_cost = base_amount * segment_mult
    else:
        # Use actual parts and labor costs
        total_cost = parts_total + labor_total
        
        # Add 15% for miscellaneous (paint, supplies, etc.)
        total_cost *= 1.15
    
    cost_breakdown = {
        'parts_cost': parts_total,
        'labor_cost': labor_total,
        'parts_breakdown': parts_breakdown,
        'labor_rate': base_labor_rate,
        'segment_applied': segment
    }
    
    return round(total_cost, 2), cost_breakdown

def get_cost_band(estimated_cost):
    """Determine which cost band the estimate falls into"""
    for band_name, band_info in COST_BANDS.items():
        min_cost, max_cost = band_info['range']
        if min_cost <= estimated_cost <= max_cost:
            return band_name, band_info
    return 'Critical', COST_BANDS['Critical']

def generate_cost_analysis_report(cost_data, detections_df, vehicle_info, cost_breakdown):
    """Generate a comprehensive cost analysis report"""
    dsi = cost_data['dsi']
    confidence_score = cost_data['confidence_score']
    estimated_cost = cost_data['estimated_cost']
    band_name = cost_data['band_name']
    
    # Vehicle information
    vehicle_make = vehicle_info.get('vehicle_make', 'Unknown')
    vehicle_model = vehicle_info.get('vehicle_model', 'Unknown')
    vehicle_year = vehicle_info.get('vehicle_year', 'Unknown')
    vehicle_segment = vehicle_info.get('vehicle_segment', 'Unknown')
    
    report = f"""
### 🚗 Vehicle Information

**Make:** {vehicle_make}  
**Model:** {vehicle_model}  
**Year:** {vehicle_year}  
**Segment:** {vehicle_segment}

---

### 💰 Cost Analysis Summary

**Damage Severity Index (DSI):** `{dsi:.2f}`  
**Analysis Confidence:** `{confidence_score:.1f}%`  
**Estimated Claim Cost:** `₹{estimated_cost:,.0f}`  
**Cost Band:** {COST_BANDS[band_name]['icon']} **{band_name}** ({COST_BANDS[band_name]['range'][0]:,} - {COST_BANDS[band_name]['range'][1] if COST_BANDS[band_name]['range'][1] != float('inf') else '∞'})

---

### 📊 Cost Breakdown
"""
    
    if cost_breakdown.get('parts_breakdown'):
        report += "\n**Parts & Labor Details:**\n\n"
        for item in cost_breakdown['parts_breakdown']:
            report += f"- **{item['part']}**\n"
            report += f"  - Part Cost: ₹{item['part_cost']:,.0f}\n"
            report += f"  - Labor: {item['labor_hours']:.1f} hrs × ₹{cost_breakdown['labor_rate']}/hr = ₹{item['labor_cost']:,.0f}\n"
            report += f"  - Subtotal: **₹{item['subtotal']:,.0f}**\n\n"
        
        report += f"\n**Summary:**\n"
        report += f"- Total Parts: ₹{cost_breakdown['parts_cost']:,.0f}\n"
        report += f"- Total Labor: ₹{cost_breakdown['labor_cost']:,.0f}\n"
        report += f"- Misc. (15%): ₹{(estimated_cost - cost_breakdown['parts_cost'] - cost_breakdown['labor_cost']):,.0f}\n"
        report += f"- **Grand Total: ₹{estimated_cost:,.0f}**\n"
    
    report += f"""

---

### 🔬 Damage Severity Analysis

**Detected Damages:**
"""
    
    for item in cost_data['breakdown']:
        report += f"\n- **{item['damage_type'].title()}**"
        report += f"\n  - Confidence: {item['confidence']*100:.1f}%"
        report += f"\n  - Severity Weight: {item['severity_weight']:.1f}"
        report += f"\n  - Part Multiplier: {item['part_multiplier']:.2f}x"
        if item.get('matched_parts'):
            report += f"\n  - Affected Parts: {', '.join(item['matched_parts'])}"
        report += f"\n  - DSI Contribution: **{item['dsi_contribution']:.2f}** points\n"
    
    report += f"""

---

### 📈 Methodology

Our cost estimation uses a **Weighted Damage Severity Index (DSI)** combined with vehicle-specific pricing:

```
DSI = Σ(Detection_Confidence × Severity_Weight × Quantity_Factor × Part_Multiplier)
Cost = (Parts_Cost + Labor_Cost) × Complexity_Factor
```

**Factors Applied:**
- Labor Rate: ₹{cost_breakdown.get('labor_rate', 0)}/hour (based on {cost_breakdown.get('segment_applied', 'vehicle')} segment)
- Vehicle Segment Pricing: {vehicle_segment}
- Repair Complexity: {vehicle_info.get('repair_complexity', 'moderate').title()}

---

### 🎯 Confidence Factors

- **Total Detections:** {cost_data['total_detections']}
- **Overall Confidence:** {confidence_score:.1f}% (weighted by damage severity)
- **Cost Range (±20%):** ₹{cost_data['cost_range'][0]:,.0f} - ₹{cost_data['cost_range'][1]:,.0f}
- **Average Part Multiplier:** {cost_data.get('average_part_multiplier', 1.0)}x

---

**Overall Assessment:** {vehicle_info.get('overall_assessment', 'Detailed assessment pending')}
"""
    
    return report

# --- Core Functions ---
def process_image_yolo(image, model, conf_threshold=0.25):
    """Process image with YOLO model and return results."""
    try:
        if image.mode != 'RGB':
            image = image.convert('RGB')
        results = model(np.array(image), conf=conf_threshold)
        annotated_img = results[0].plot()
        return Image.fromarray(annotated_img), results[0]
    except Exception as e:
        st.error(f"Error during YOLO processing: {e}")
        return None, None

def get_gemini_verification(yolo_results, user_description, gemini_model):
    """Generate verification from Gemini."""
    if not user_description:
        return "Please provide a text description to run the verification."

    try:
        detected_objects = [yolo_results.names[int(cls)] for cls in yolo_results.boxes.cls]
        detection_summary = f"The model detected: {', '.join(set(detected_objects))}." if detected_objects else "No objects were detected."

        prompt = f"""
        As an expert damage assessment verifier for Chubb Insurance, compare the AI's findings with the user's description.

        **IMPORTANT CONTEXT:** 
        - All detected damages and user claims refer to VEHICLE/CAR PARTS ONLY (e.g., bumper, door, windshield, mirror, hood, fender, etc.)
        - Be consistent in your scoring across multiple evaluations
        - Focus on the specific damage types (scratch, dent, crack, broken, etc.) mentioned for car parts
        - Do not overfit or be overly lenient - provide realistic, evidence-based scores

        - **AI Model's Findings:** "{detection_summary}"
        - **User's Description:** "{user_description}"

        Provide your analysis in the following structure:

        1.  **Similarity Score (0-100%):** Measures how EXACTLY the user's claim matches the AI findings.
            - 100% = Perfect match: user claimed exactly what was detected, nothing more, nothing less
            - 90-95% = Very close match: minor differences in wording or detail level
            - 70-85% = Partial match: user claimed some but not all detected damages (underreporting)
            - 50-65% = Moderate match: significant overlap but notable differences
            - 30-45% = Overclaim: user claimed MORE than what was detected
            - 0-25% = Mismatch: user's claim doesn't align with detections
            - Be consistent: same description + same detection = same score
        
        2.  **Claim Score (0-100%):** Measures if the claimed damages are AT LEAST PRESENT in the detected features.
            - 90-100% = All claimed damages ARE detected (claim is valid/subset of reality)
            - 70-85% = Most claimed damages are detected (partially valid claim)
            - 50-65% = Some claimed damages are detected (mixed validity)
            - 30-45% = Few claimed damages are detected (mostly invalid)
            - 0-25% = Claimed damages are NOT detected (invalid claim/false claim)
            - Focus: Does the evidence support what the user claimed?
            - Be realistic and consistent across evaluations
            
        3.  **Claim Assessment:** One of the following:
            - "Valid Claim - All reported damages detected" (Claim Score 90-100%)
            - "Partial Claim - Some damages unreported" (Similarity Score 70-85%, Claim Score 90-100%)
            - "Overclaim - Claimed damages exceed detection" (Similarity Score 30-50%, Claim Score 30-50%)
            - "Mismatch - Significant discrepancies found" (Both scores low)
        
        4.  **Analysis:** Explain your reasoning, noting:
            - Which CAR PART damages match between claim and detection (affects both scores)
            - Which CAR PART damages were claimed but not detected (lowers Claim Score significantly, lowers Similarity Score)
            - Which CAR PART damages were detected but not claimed (lowers Similarity Score only, Claim Score stays high)
            - Remember: all items are vehicle parts and damage types
            
        5.  **Conclusion:** State if they are in agreement, partial agreement, or disagreement.

        **SCORING LOGIC SUMMARY:**
        - Similarity Score: Exact match metric (perfect alignment gets 100%)
        - Claim Score: Evidence support metric (if claim ⊆ detection, score is high)
        
        **CONSISTENCY GUIDELINES:**
        - Always interpret damages in the context of vehicle parts
        - Maintain consistent scoring criteria across all evaluations
        - Don't change interpretation between API calls for similar inputs
        - Be objective and evidence-based, not overly generous or harsh

        Format the response in clear, professional Markdown with clear sections.
        """
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error during Gemini verification: {str(e)}"

# --- Main Application UI ---
def main():
    # --- Enhanced CSS ---
    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Lexend:wght@300;400;600;700&display=swap');

            html, body, [class*="st-"] {
                font-family: 'Lexend', sans-serif;
            }
            .stApp {
                background: #f0f3f8;
            }
            h1, h2, h3 {
                color: #002256;
            }
            .st-emotion-cache-1y4p8pa {
                 padding: 2rem 2.5rem 5rem;
            }

            .card {
                background-color: white;
                border-radius: 12px;
                padding: 25px 30px;
                margin-bottom: 2rem;
                box-shadow: 0 4px 15px rgba(0, 34, 86, 0.08);
                transition: box-shadow 0.3s ease-in-out;
            }
            .card:hover {
                 box-shadow: 0 6px 25px rgba(0, 34, 86, 0.12);
            }

            .metric-card {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 20px;
                border-radius: 10px;
                color: white;
                text-align: center;
                margin: 10px 0;
            }
            
            .metric-value {
                font-size: 2.5em;
                font-weight: 700;
                margin: 10px 0;
            }
            
            .metric-label {
                font-size: 0.9em;
                opacity: 0.9;
                text-transform: uppercase;
                letter-spacing: 1px;
            }

            .stButton>button {
                border-radius: 8px;
                background-color: #00a1de;
                color: white;
                border: none;
                font-weight: 600;
                font-size: 16px;
                padding: 12px 20px;
                transition: all 0.3s ease;
                box-shadow: 0 2px 5px rgba(0, 161, 222, 0.2);
            }
            .stButton>button:hover {
                background-color: #007bab;
                transform: translateY(-2px);
                box-shadow: 0 4px 10px rgba(0, 123, 171, 0.3);
            }

            .st-emotion-cache-s2238c, .stTextArea textarea {
                border-radius: 8px !important;
                border: 1px solid #cdd4e0 !important;
                background-color: #f8faff;
            }
            
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            .results-container {
                animation: fadeIn 0.5s ease-out forwards;
            }

            @keyframes scan {
                0% { transform: translateY(0); }
                100% { transform: translateY(300px); }
            }
            
            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.5; }
            }

            .processing-overlay {
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background: rgba(0, 34, 86, 0.95);
                z-index: 9999;
                display: flex;
                flex-direction: column;
                justify-content: center;
                align-items: center;
                animation: fadeIn 0.3s ease-out;
            }

            .scanner-container {
                width: 400px;
                height: 400px;
                border: 3px solid #00a1de;
                border-radius: 12px;
                position: relative;
                overflow: hidden;
                background: rgba(0, 161, 222, 0.05);
                box-shadow: 0 0 30px rgba(0, 161, 222, 0.3);
                display: flex;
                align-items: center;
                justify-content: center;
            }

            .scanner-image {
                width: 90%;
                height: 90%;
                object-fit: contain;
                border-radius: 8px;
                opacity: 0.7;
            }

            .scan-line {
                position: absolute;
                width: 100%;
                height: 3px;
                background: linear-gradient(90deg, transparent, #00a1de, transparent);
                box-shadow: 0 0 10px #00a1de;
                animation: scan 2s linear infinite;
                z-index: 10;
            }

            .processing-text {
                color: white;
                font-size: 24px;
                font-weight: 600;
                margin-top: 30px;
                animation: pulse 1.5s ease-in-out infinite;
            }

            .processing-step {
                color: #00a1de;
                font-size: 18px;
                margin-top: 20px;
                font-weight: 500;
                text-align: center;
                max-width: 600px;
                padding: 15px 30px;
                background: rgba(0, 161, 222, 0.1);
                border-radius: 8px;
                border-left: 4px solid #00a1de;
            }
            
            .step-icon {
                display: inline-block;
                margin-right: 10px;
                font-size: 20px;
            }
            
            .step-complete {
                color: #28a745;
                opacity: 0.6;
            }
            
            .step-active {
                color: #00a1de;
                animation: pulse 1.5s ease-in-out infinite;
            }

            .dots::after {
                content: '';
                animation: dots 1.5s steps(4, end) infinite;
            }

            @keyframes dots {
                0%, 20% { content: ''; }
                40% { content: '.'; }
                60% { content: '..'; }
                80%, 100% { content: '...'; }
            }

        </style>
    """, unsafe_allow_html=True)

    # --- Session State Initialization ---
    if 'processing_complete' not in st.session_state:
        st.session_state.processing_complete = False
        st.session_state.result_img = None
        st.session_state.yolo_results_df = None
        st.session_state.gemini_verification = ""
        st.session_state.cost_data = None
        st.session_state.vehicle_info = None
        st.session_state.cost_breakdown = None
        st.session_state.is_processing = False
        st.session_state.tampering_data = None

    # --- Header ---
    with st.container():
        col_header1, col_header2 = st.columns([1, 5])
        with col_header1:
            st.image("logo.png", width=120)
        with col_header2:
            st.title("AI Damage Inspector")
            st.markdown("AI-powered vehicle damage detection with intelligent cost estimation")
    st.markdown("<br>", unsafe_allow_html=True)

    # --- Model Loading ---
    yolo_model = load_yolo_model()
    gemini_model = load_gemini_model()
    if not yolo_model or not gemini_model:
        st.warning("One or more AI models could not be loaded. The application cannot proceed.")
        st.stop()

    # --- Input Section ---
    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📄 1. Submit Claim Evidence")
        st.markdown("Upload a clear image of the damaged vehicle and describe the damage.")

        input_col1, input_col2 = st.columns(2)
        with input_col1:
            uploaded_file = st.file_uploader("Upload vehicle damage image", type=['jpg', 'jpeg', 'png'], label_visibility="collapsed")
        with input_col2:
            user_description = st.text_area("Describe the damage", height=155, placeholder="e.g., 'Front bumper has a large dent and the right headlight is cracked.'", label_visibility="collapsed")
        
        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("🔎 Analyze Damage & Estimate Cost", use_container_width=True, type="primary"):
            if uploaded_file is None or not user_description:
                st.error("Please upload an image and provide a description to proceed.")
            else:
                st.session_state.processing_complete = False
                st.session_state.is_processing = True
                image = Image.open(uploaded_file)
                
                # Convert image to base64 for display in HTML
                buffered = io.BytesIO()
                image.save(buffered, format="PNG")
                img_str = base64.b64encode(buffered.getvalue()).decode()
                
                animation_placeholder = st.empty()
                
                # Step 1: Identify vehicle and parts with Gemini
                animation_placeholder.markdown(f"""
                    <div class="processing-overlay">
                        <div class="scanner-container">
                            <img src="data:image/png;base64,{img_str}" class="scanner-image" />
                            <div class="scan-line"></div>
                        </div>
                        <div class="processing-text">Analyzing Vehicle<span class="dots"></span></div>
                        <div class="processing-step step-active">
                            <span class="step-icon">🚗</span>Step 1/5: Identifying vehicle model and parts...
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                vehicle_response = identify_vehicle_and_parts(image, gemini_model)
                vehicle_info = parse_vehicle_info(vehicle_response)
                st.session_state.vehicle_info = vehicle_info
                time.sleep(0.5)
                
                # Step 2: Analyze image for tampering
                animation_placeholder.markdown(f"""
                    <div class="processing-overlay">
                        <div class="scanner-container">
                            <img src="data:image/png;base64,{img_str}" class="scanner-image" />
                            <div class="scan-line"></div>
                        </div>
                        <div class="processing-text">Analyzing Vehicle<span class="dots"></span></div>
                        <div class="processing-step step-complete">
                            <span class="step-icon">✅</span>Step 1/5: Vehicle identified - {vehicle_info.get('vehicle_make', 'Unknown')} {vehicle_info.get('vehicle_model', 'Unknown')}
                        </div>
                        <div class="processing-step step-active">
                            <span class="step-icon">🔍</span>Step 2/5: Analyzing image authenticity and tampering...
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                tampering_response = detect_image_tampering(image, gemini_model)
                tampering_data = parse_tampering_analysis(tampering_response)
                st.session_state.tampering_data = tampering_data
                time.sleep(0.5)
                
                # Step 3: Run YOLO detection
                animation_placeholder.markdown(f"""
                    <div class="processing-overlay">
                        <div class="scanner-container">
                            <img src="data:image/png;base64,{img_str}" class="scanner-image" />
                            <div class="scan-line"></div>
                        </div>
                        <div class="processing-text">Analyzing Vehicle<span class="dots"></span></div>
                        <div class="processing-step step-complete">
                            <span class="step-icon">✅</span>Step 1/5: Vehicle identified
                        </div>
                        <div class="processing-step step-complete">
                            <span class="step-icon">✅</span>Step 2/5: Authenticity verified
                        </div>
                        <div class="processing-step step-active">
                            <span class="step-icon">🎯</span>Step 3/5: Running AI damage detection...
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                result_img, yolo_results = process_image_yolo(image, yolo_model)
                time.sleep(0.5)
                
                if result_img and yolo_results is not None:
                    # Step 4: Get Gemini verification
                    damage_count = len(yolo_results.boxes) if yolo_results else 0
                    animation_placeholder.markdown(f"""
                        <div class="processing-overlay">
                            <div class="scanner-container">
                                <img src="data:image/png;base64,{img_str}" class="scanner-image" />
                                <div class="scan-line"></div>
                            </div>
                            <div class="processing-text">Analyzing Vehicle<span class="dots"></span></div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 1/5: Vehicle identified
                            </div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 2/5: Authenticity verified
                            </div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 3/5: Detected {damage_count} damage(s)
                            </div>
                            <div class="processing-step step-active">
                                <span class="step-icon">🤖</span>Step 4/5: Cross-verifying findings with AI...
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.session_state.gemini_verification = get_gemini_verification(yolo_results, user_description, gemini_model)
                    st.session_state.result_img = result_img
                    time.sleep(0.5)
                    
                    # Step 5: Calculate costs
                    animation_placeholder.markdown(f"""
                        <div class="processing-overlay">
                            <div class="scanner-container">
                                <img src="data:image/png;base64,{img_str}" class="scanner-image" />
                                <div class="scan-line"></div>
                            </div>
                            <div class="processing-text">Analyzing Vehicle<span class="dots"></span></div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 1/5: Vehicle identified
                            </div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 2/5: Authenticity verified
                            </div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 3/5: Damage detected
                            </div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 4/5: Cross-verification complete
                            </div>
                            <div class="processing-step step-active">
                                <span class="step-icon">💰</span>Step 5/5: Calculating repair costs...
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    if len(yolo_results.boxes) > 0:
                        detections = [{"Damage Type": yolo_results.names[int(box.cls[0])], "Confidence": f"{float(box.conf[0]):.2%}"} for box in yolo_results.boxes]
                        st.session_state.yolo_results_df = pd.DataFrame(detections)
                        
                        # Calculate DSI and costs
                        severity_data = calculate_damage_severity_index(st.session_state.yolo_results_df, vehicle_info)
                        estimated_cost, cost_breakdown = estimate_claim_cost(severity_data['dsi'], vehicle_info)
                        band_name, band_info = get_cost_band(estimated_cost)
                        
                        cost_range = (estimated_cost * 0.8, estimated_cost * 1.2)
                        
                        st.session_state.cost_data = {
                            **severity_data,
                            'estimated_cost': estimated_cost,
                            'band_name': band_name,
                            'band_info': band_info,
                            'cost_range': cost_range
                        }
                        st.session_state.cost_breakdown = cost_breakdown
                    else:
                        st.session_state.yolo_results_df = pd.DataFrame()
                        st.session_state.cost_data = None
                        st.session_state.cost_breakdown = None
                    
                    time.sleep(0.5)
                    
                    # Final step - Complete
                    animation_placeholder.markdown(f"""
                        <div class="processing-overlay">
                            <div class="scanner-container">
                                <img src="data:image/png;base64,{img_str}" class="scanner-image" />
                                <div class="scan-line"></div>
                            </div>
                            <div class="processing-text" style="color: #28a745;">Analysis Complete! ✅</div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 1/5: Vehicle identified
                            </div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 2/5: Authenticity verified
                            </div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 3/5: Damage detected
                            </div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 4/5: Cross-verification complete
                            </div>
                            <div class="processing-step step-complete">
                                <span class="step-icon">✅</span>Step 5/5: Cost calculation complete
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    time.sleep(1)
                    st.session_state.processing_complete = True
                    st.session_state.is_processing = False
                    
                    animation_placeholder.empty()
                else:
                    animation_placeholder.empty()
                    st.error("Failed to process the image. Please try a different one.")
                    st.session_state.is_processing = False
                
                if st.session_state.processing_complete:
                    st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

    # --- Output Section ---
    if st.session_state.processing_complete:
        st.markdown('<div class="card results-container">', unsafe_allow_html=True)
        st.subheader("💡 2. Review Analysis Results")
        st.markdown("Comprehensive AI-powered damage assessment and cost estimation")

        tab1, tab2, tab3, tab4, tab5 = st.tabs(["💰 Claim Cost Band", "✅ AI Verification", "🖼️ Annotated Image", "📊 Detection Details", "🔒 Tampering Analysis"])

        with tab1:
            if st.session_state.cost_data and st.session_state.vehicle_info:
                cost_data = st.session_state.cost_data
                vehicle_info = st.session_state.vehicle_info
                cost_breakdown = st.session_state.cost_breakdown
                band_name = cost_data['band_name']
                band_info = cost_data['band_info']
                
                # Display vehicle info banner
                st.info(f"🚗 **Vehicle Identified:** {vehicle_info.get('vehicle_make', 'Unknown')} {vehicle_info.get('vehicle_model', 'Unknown')} ({vehicle_info.get('vehicle_year', 'Unknown')}) - {vehicle_info.get('vehicle_segment', 'Unknown')} Segment")
                
                # Display cost metrics in 3 columns
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""
                    <div class="metric-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
                        <div class="metric-label">Estimated Cost</div>
                        <div class="metric-value">₹{cost_data['estimated_cost']:,.0f}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                        <div class="metric-label">Confidence Score</div>
                        <div class="metric-value">{cost_data['confidence_score']:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div class="metric-card" style="background: linear-gradient(135deg, {band_info['color']} 0%, {band_info['color']}dd 100%);">
                        <div class="metric-label">Cost Band</div>
                        <div class="metric-value">{band_info['icon']} {band_name}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Display detailed cost analysis report
                st.markdown(generate_cost_analysis_report(cost_data, st.session_state.yolo_results_df, vehicle_info, cost_breakdown))
            else:
                st.info("🔍 No damages detected or vehicle information unavailable.")
                if st.session_state.vehicle_info:
                    st.write("**Vehicle Analysis:**")
                    st.json(st.session_state.vehicle_info)
        
        with tab2:
            if st.session_state.gemini_verification:
                st.markdown("### 🔍 AI Verification & Claim Analysis")
                st.markdown("Cross-verification of user's claim against AI detection results")
                st.markdown(st.session_state.gemini_verification)
            else:
                st.info("No verification data available.")
            
        with tab3:
            if st.session_state.result_img:
                st.image(st.session_state.result_img, caption="AI-detected damages are highlighted in the image", use_container_width=True)
            
        with tab4:
            if st.session_state.yolo_results_df is not None and not st.session_state.yolo_results_df.empty:
                st.markdown("### Detected Damage Types")
                st.dataframe(st.session_state.yolo_results_df, use_container_width=True, hide_index=True)
                
                # Add damage distribution chart
                st.markdown("### Damage Distribution")
                damage_counts = st.session_state.yolo_results_df['Damage Type'].value_counts()
                st.bar_chart(damage_counts)
            else:
                st.info("No specific damages were detected by the vision model.")
        
        with tab5:
            if st.session_state.tampering_data:
                tampering_data = st.session_state.tampering_data
                tampering_score = tampering_data.get('tampering_score', 0)
                
                # Determine color based on tampering score
                if tampering_score < 25:
                    score_color = "#28a745"  # Green
                    risk_icon = "✅"
                elif tampering_score < 50:
                    score_color = "#ffc107"  # Yellow
                    risk_icon = "⚠️"
                elif tampering_score < 75:
                    score_color = "#fd7e14"  # Orange
                    risk_icon = "🚨"
                else:
                    score_color = "#dc3545"  # Red
                    risk_icon = "🛑"
                
                # Display tampering score metrics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""
                    <div class="metric-card" style="background: linear-gradient(135deg, {score_color} 0%, {score_color}dd 100%);">
                        <div class="metric-label">Tampering Score</div>
                        <div class="metric-value">{risk_icon} {tampering_score}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="metric-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
                        <div class="metric-label">Confidence Level</div>
                        <div class="metric-value">{tampering_data.get('confidence_level', 'Unknown')}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    risk_level = tampering_data.get('fraud_risk_level', 'Unknown')
                    st.markdown(f"""
                    <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                        <div class="metric-label">Fraud Risk</div>
                        <div class="metric-value">{risk_level}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Detailed explanation
                st.markdown("### 🔍 Forensic Analysis Report")
                st.markdown(tampering_data.get('detailed_explanation', 'No detailed explanation available.'))
                
                # Analysis breakdown
                if tampering_data.get('analysis'):
                    st.markdown("### 📋 Technical Analysis Breakdown")
                    analysis = tampering_data['analysis']
                    
                    col_left, col_right = st.columns(2)
                    
                    with col_left:
                        if analysis.get('lighting_shadows'):
                            st.markdown("**💡 Lighting & Shadows:**")
                            st.info(analysis['lighting_shadows'])
                        
                        if analysis.get('compression_artifacts'):
                            st.markdown("**🗜️ Compression Artifacts:**")
                            st.info(analysis['compression_artifacts'])
                        
                        if analysis.get('noise_patterns'):
                            st.markdown("**📊 Noise Patterns:**")
                            st.info(analysis['noise_patterns'])
                    
                    with col_right:
                        if analysis.get('color_consistency'):
                            st.markdown("**🎨 Color Consistency:**")
                            st.info(analysis['color_consistency'])
                        
                        if analysis.get('perspective_geometry'):
                            st.markdown("**📐 Perspective & Geometry:**")
                            st.info(analysis['perspective_geometry'])
                
                # Red flags and authentic indicators
                col_flags, col_auth = st.columns(2)
                
                with col_flags:
                    st.markdown("### 🚩 Red Flags Detected")
                    red_flags = tampering_data.get('red_flags', [])
                    if red_flags and len(red_flags) > 0 and red_flags[0]:
                        for flag in red_flags:
                            if flag:
                                st.error(f"❌ {flag}")
                    else:
                        st.success("✅ No significant red flags detected")
                
                with col_auth:
                    st.markdown("### ✅ Authenticity Indicators")
                    auth_indicators = tampering_data.get('authentic_indicators', [])
                    if auth_indicators and len(auth_indicators) > 0 and auth_indicators[0]:
                        for indicator in auth_indicators:
                            if indicator:
                                st.success(f"✓ {indicator}")
                    else:
                        st.warning("⚠️ Limited authenticity indicators found")
                
                # Recommendations
                st.markdown("### 💼 Recommendations")
                recommendations = tampering_data.get('recommendations', 'No specific recommendations available.')
                if tampering_score >= 50:
                    st.warning(f"⚠️ **Action Required:** {recommendations}")
                    st.error("🔴 **High tampering risk detected. Manual investigation strongly recommended before proceeding with claim.**")
                elif tampering_score >= 25:
                    st.info(f"ℹ️ {recommendations}")
                    st.warning("🟡 **Moderate risk. Additional verification recommended.**")
                else:
                    st.success(f"✅ {recommendations}")
                    st.success("🟢 **Low tampering risk. Image appears authentic.**")
            else:
                st.info("🔍 Tampering analysis not available. Please analyze an image first.")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # --- Action Buttons ---
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📤 3. Next Steps")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📧 Email Report", use_container_width=True):
                st.info("Email functionality would be implemented here")
        
        with col2:
            if st.button("💾 Download PDF", use_container_width=True):
                st.info("PDF generation would be implemented here")
        
        with col3:
            if st.button("🔄 Analyze Another", use_container_width=True):
                # Reset session state
                for key in ['processing_complete', 'result_img', 'yolo_results_df', 
                           'gemini_verification', 'cost_data', 'vehicle_info', 'cost_breakdown', 'tampering_data']:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()