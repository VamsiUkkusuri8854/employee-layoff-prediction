import os
import json
import pickle
import numpy as np

def run_tests():
    print("--- Running Automated Model Verification Checks ---")
    
    # 1. Check Configuration File
    config_path = "models/model_config.json"
    if not os.path.exists(config_path):
        print("FAIL: models/model_config.json does not exist.")
        return False
    print("PASS: models/model_config.json exists.")
    
    with open(config_path, "r") as f:
        config = json.load(f)
        
    # 2. Check Preprocessing Scaler
    scaler_path = "models/scaler.pkl"
    if not os.path.exists(scaler_path):
        print("FAIL: models/scaler.pkl does not exist.")
        return False
    print("PASS: models/scaler.pkl exists.")
    
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    print("PASS: Preprocessing scaler successfully loaded.")
    
    # 3. Check Model File
    model_path = config.get("model_path", "")
    if not os.path.exists(model_path):
        print(f"FAIL: Selected model file at {model_path} does not exist.")
        return False
    print(f"PASS: Selected model file exists at {model_path}.")
    
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print("PASS: Model successfully loaded.")
    
    # 4. Check Sequence Configuration
    seq_len = config.get("sequence_length", 0)
    if seq_len != 7:
        print(f"FAIL: Sequence length in config is {seq_len}, expected 7.")
        return False
    print("PASS: Sequence length configured correctly (7 quarters).")
    
    # 5. Check Input Features Shape
    input_features = config.get("input_features", [])
    expected_feature_count = 91 # 7 quarters * 13 features
    if len(input_features) != expected_feature_count:
        print(f"FAIL: Input feature names count is {len(input_features)}, expected {expected_feature_count}.")
        return False
    print(f"PASS: Input features configured correctly (shape matches {expected_feature_count} flattened features).")
    
    # 6. Pass Valid Mock Sample through model
    # Shape should be (1, 91) representing 7 quarters * 13 features
    mock_input = np.zeros((1, expected_feature_count))
    try:
        proba = model.predict_proba(mock_input)[0, 1]
        print(f"PASS: Mock sample successfully passed through model. Probability output: {proba:.4f}")
        if 0.0 <= proba <= 1.0:
            print("PASS: Output probability is within valid range [0, 1].")
        else:
            print(f"FAIL: Probability output {proba} is outside valid range [0, 1].")
            return False
    except Exception as e:
        print(f"FAIL: Prediction failed with error: {str(e)}")
        return False
        
    print("\n--- ALL AUTOMATED VERIFICATION CHECKS PASSED ---")
    return True

if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
