"""Test inference functions with sample data."""
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.inference import predict_anxiety, predict_profile

# Test input matching the form fields
test_input = {
    'Hours': 10,
    'Age': 25,
    'Gender': 'Male',
    'Playstyle': 'Singleplayer',
    'earnings': 'I play for fun',
    'whyplay': 'having fun',
    'Work': 'Employed',
    'Degree': 'Bachelor',
    'streams': 0,
    'Narcissism': 15,
    'SPIN_T': 10,
    'SWL_T': 20
}

print("=" * 70)
print("TESTING INFERENCE FUNCTIONS")
print("=" * 70)

print("\n[1/2] Testing anxiety prediction...")
print("-" * 70)
try:
    result = predict_anxiety(test_input)
    print("✓ Anxiety Prediction Result:")
    print(f"  Band: {result['anxiety_band']}")
    print(f"  Confidence: {result['confidence']}")
    print(f"  Disclaimer: {result['disclaimer']}")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n[2/2] Testing profile prediction...")
print("-" * 70)
try:
    profile = predict_profile(test_input)
    print("✓ Profile Prediction Result:")
    print(f"  Cluster ID: {profile['cluster_id']}")
    print(f"  Name: {profile['profile_name']}")
    print(f"  Description: {profile['profile_description'][:100]}...")
    print(f"  Disclaimer: {profile['disclaimer']}")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("TESTS COMPLETE")
print("=" * 70)
