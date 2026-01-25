"""Test inference with multiple diverse inputs."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.inference import predict_anxiety, predict_profile

test_cases = [
    {
        'name': 'Casual Solo Player',
        'input': {
            'Hours': 5,
            'Age': 30,
            'Gender': 'Female',
            'Playstyle': 'Singleplayer',
            'earnings': 'I play for fun',
            'whyplay': 'relaxing',
            'Work': 'Employed',
            'Degree': 'Bachelor',
            'streams': 0,
            'Narcissism': 10,
            'SPIN_T': 5,
            'SWL_T': 30
        }
    },
    {
        'name': 'Competitive Multiplayer Streamer',
        'input': {
            'Hours': 40,
            'Age': 22,
            'Gender': 'Male',
            'Playstyle': 'Multiplayer',
            'earnings': 'I play mostly for fun but earn a little on the side (tournament winnings, streaming, etc)',
            'whyplay': 'winning',
            'Work': 'Student at college / university',
            'Degree': 'High school diploma (or equivalent)',
            'streams': 1,
            'Narcissism': 30,
            'SPIN_T': 25,
            'SWL_T': 15
        }
    },
    {
        'name': 'Moderate Player',
        'input': {
            'Hours': 15,
            'Age': 28,
            'Gender': 'Male',
            'Playstyle': 'Multiplayer',
            'earnings': 'I play for fun',
            'whyplay': 'improving',
            'Work': 'Employed',
            'Degree': 'Master´(or equivalent)',
            'streams': 0,
            'Narcissism': 20,
            'SPIN_T': 15,
            'SWL_T': 22
        }
    }
]

print("=" * 70)
print("TESTING INFERENCE WITH DIVERSE INPUTS")
print("=" * 70)

for i, test_case in enumerate(test_cases, 1):
    print(f"\n[Test {i}/3] {test_case['name']}")
    print("-" * 70)
    
    try:
        # Predict anxiety
        anxiety_result = predict_anxiety(test_case['input'])
        print(f"✓ Anxiety: {anxiety_result['anxiety_band']} (confidence: {anxiety_result['confidence']:.2%})")
        
        # Predict profile
        profile_result = predict_profile(test_case['input'])
        print(f"✓ Profile: {profile_result['profile_name']}")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 70)
print("ALL TESTS COMPLETE")
print("=" * 70)
