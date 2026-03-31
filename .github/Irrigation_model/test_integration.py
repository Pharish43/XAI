"""
Integration Tests for Irrigation XAI System
Tests: API connectivity, predictions, explanations, and end-to-end workflow
"""

import requests
import numpy as np
import json
from typing import Dict, Any
import time
import sys


class XAISystemTester:
    """Test suite for XAI system"""

    def __init__(self, api_url: str = "http://localhost:5000"):
        self.api_url = api_url
        self.test_results = []

    def log_test(self, test_name: str, passed: bool, message: str = ""):
        """Log test result"""
        status = "✅ PASS" if passed else "❌ FAIL"
        self.test_results.append({
            "name": test_name,
            "passed": passed,
            "message": message
        })
        print(f"{status} | {test_name}")
        if message:
            print(f"     └─ {message}")

    def test_api_health(self) -> bool:
        """Test 1: API is running and healthy"""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            passed = response.status_code == 200
            data = response.json()

            self.log_test(
                "API Health Check",
                passed,
                f"Status: {response.status_code}, Model loaded: {data.get('model_loaded')}"
            )
            return passed
        except Exception as e:
            self.log_test("API Health Check", False, f"Connection error: {e}")
            return False

    def test_model_info(self) -> bool:
        """Test 2: Model information endpoint"""
        try:
            response = requests.get(f"{self.api_url}/model-info", timeout=5)
            passed = response.status_code == 200
            data = response.json()

            message = f"Type: {data.get('model_type')}, Features: {data.get('num_features')}"
            self.log_test("Model Info Endpoint", passed, message)
            return passed
        except Exception as e:
            self.log_test("Model Info Endpoint", False, str(e))
            return False

    def test_prediction_only(self) -> bool:
        """Test 3: Prediction endpoint (without explanation)"""
        try:
            test_features = [
                25, 65, 70, 100, 150, 120, 80, 7.0, 1.5, 8, 150, 2,
                15, 100, 3, 200, 8, 9, 2, 5, 2, 3, 2, 3, 75, 3
            ]

            response = requests.post(
                f"{self.api_url}/predict",
                json={"features": test_features},
                timeout=10
            )
            passed = response.status_code == 200
            data = response.json()

            if passed:
                prediction = data.get('irrigation_needed')
                confidence = data.get('confidence')
                message = f"Prediction: {prediction}, Confidence: {confidence:.2f}%"
                self.log_test("Prediction Endpoint", passed, message)
            else:
                self.log_test("Prediction Endpoint", False, f"Status: {response.status_code}")

            return passed
        except Exception as e:
            self.log_test("Prediction Endpoint", False, str(e))
            return False

    def test_explain_only(self) -> bool:
        """Test 4: Explain endpoint (without prediction)"""
        try:
            test_features = [
                25, 65, 70, 100, 150, 120, 80, 7.0, 1.5, 8, 150, 2,
                15, 100, 3, 200, 8, 9, 2, 5, 2, 3, 2, 3, 75, 3
            ]

            response = requests.post(
                f"{self.api_url}/explain",
                json={"features": test_features},
                timeout=15  # SHAP can be slow
            )
            passed = response.status_code == 200
            data = response.json()

            if passed:
                method = data.get('method')
                num_features = len(data.get('explanations', []))
                message = f"Method: {method}, Explained features: {num_features}"
                self.log_test("Explain Endpoint", passed, message)
            else:
                self.log_test("Explain Endpoint", False, f"Status: {response.status_code}")

            return passed
        except Exception as e:
            self.log_test("Explain Endpoint", False, str(e))
            return False

    def test_predict_with_explain(self) -> bool:
        """Test 5: Combined endpoint (RECOMMENDED)"""
        try:
            test_features = [
                25, 65, 70, 100, 150, 120, 80, 7.0, 1.5, 8, 150, 2,
                15, 100, 3, 200, 8, 9, 2, 5, 2, 3, 2, 3, 75, 3
            ]

            response = requests.post(
                f"{self.api_url}/predict-with-explain",
                json={"features": test_features},
                timeout=15
            )
            passed = response.status_code == 200
            data = response.json()

            if passed:
                prediction = data.get('prediction', {}).get('label')
                confidence = data.get('prediction', {}).get('confidence')
                num_features = len(data.get('explanation', {}).get('features', []))
                message = (
                    f"Label: {prediction}, Confidence: {confidence:.2f}%, "
                    f"Features explained: {num_features}"
                )
                self.log_test("Predict + Explain Endpoint", passed, message)
            else:
                self.log_test("Predict + Explain Endpoint", False, f"Status: {response.status_code}")

            return passed
        except Exception as e:
            self.log_test("Predict + Explain Endpoint", False, str(e))
            return False

    def test_feature_count(self) -> bool:
        """Test 6: Correct feature count"""
        try:
            response = requests.get(f"{self.api_url}/model-info", timeout=5)
            data = response.json()
            expected_features = 26
            actual_features = data.get('feature_count', 0)

            passed = actual_features == expected_features
            message = f"Expected: {expected_features}, Got: {actual_features}"
            self.log_test("Feature Count", passed, message)

            return passed
        except Exception as e:
            self.log_test("Feature Count", False, str(e))
            return False

    def test_invalid_feature_count(self) -> bool:
        """Test 7: Error handling for invalid feature count"""
        try:
            invalid_features = [1, 2, 3]  # Only 3 features instead of 26

            response = requests.post(
                f"{self.api_url}/predict",
                json={"features": invalid_features},
                timeout=5
            )
            passed = response.status_code == 400  # Should be bad request

            message = f"Status: {response.status_code}"
            self.log_test("Invalid Feature Count Handling", passed, message)

            return passed
        except Exception as e:
            self.log_test("Invalid Feature Count Handling", False, str(e))
            return False

    def test_explanation_structure(self) -> bool:
        """Test 8: Check explanation JSON structure"""
        try:
            test_features = [
                25, 65, 70, 100, 150, 120, 80, 7.0, 1.5, 8, 150, 2,
                15, 100, 3, 200, 8, 9, 2, 5, 2, 3, 2, 3, 75, 3
            ]

            response = requests.post(
                f"{self.api_url}/predict-with-explain",
                json={"features": test_features},
                timeout=15
            )
            data = response.json()

            # Check required fields
            has_prediction = 'prediction' in data
            has_explanation = 'explanation' in data
            has_probabilities = 'probabilities' in data

            passed = has_prediction and has_explanation and has_probabilities

            if passed:
                # Check nested structure
                has_features = 'features' in data.get('explanation', {})
                has_method = 'method' in data.get('explanation', {})
                passed = passed and has_features and has_method

            message = f"Prediction: {has_prediction}, Explanation: {has_explanation}, " \
                     f"Probabilities: {has_probabilities}"
            self.log_test("Explanation Structure", passed, message)

            return passed
        except Exception as e:
            self.log_test("Explanation Structure", False, str(e))
            return False

    def test_feature_importance_sorting(self) -> bool:
        """Test 9: Features sorted by magnitude"""
        try:
            test_features = [
                25, 65, 70, 100, 150, 120, 80, 7.0, 1.5, 8, 150, 2,
                15, 100, 3, 200, 8, 9, 2, 5, 2, 3, 2, 3, 75, 3
            ]

            response = requests.post(
                f"{self.api_url}/predict-with-explain",
                json={"features": test_features},
                timeout=15
            )
            data = response.json()
            features = data.get('explanation', {}).get('features', [])

            # Check if sorted by magnitude
            magnitudes = [abs(f.get('impact', 0)) for f in features]
            is_sorted = all(magnitudes[i] >= magnitudes[i+1] for i in range(len(magnitudes)-1))

            message = f"Total features: {len(features)}, Is sorted: {is_sorted}"
            self.log_test("Feature Importance Sorting", is_sorted, message)

            return is_sorted
        except Exception as e:
            self.log_test("Feature Importance Sorting", False, str(e))
            return False

    def test_confidence_range(self) -> bool:
        """Test 10: Confidence score in valid range (0-100)"""
        try:
            test_features = [
                25, 65, 70, 100, 150, 120, 80, 7.0, 1.5, 8, 150, 2,
                15, 100, 3, 200, 8, 9, 2, 5, 2, 3, 2, 3, 75, 3
            ]

            response = requests.post(
                f"{self.api_url}/predict-with-explain",
                json={"features": test_features},
                timeout=15
            )
            data = response.json()
            confidence = data.get('prediction', {}).get('confidence', -1)

            passed = 0 <= confidence <= 100
            message = f"Confidence: {confidence}%"
            self.log_test("Confidence Range", passed, message)

            return passed
        except Exception as e:
            self.log_test("Confidence Range", False, str(e))
            return False

    def run_all_tests(self):
        """Run complete test suite"""
        print("\n" + "="*60)
        print("🌱 Irrigation XAI System - Integration Tests")
        print("="*60 + "\n")

        # Start time
        start_time = time.time()

        # Run tests in order
        tests = [
            self.test_api_health,
            self.test_model_info,
            self.test_prediction_only,
            self.test_explain_only,
            self.test_predict_with_explain,
            self.test_feature_count,
            self.test_invalid_feature_count,
            self.test_explanation_structure,
            self.test_feature_importance_sorting,
            self.test_confidence_range,
        ]

        for test_func in tests:
            test_func()
            print()

        # Summary
        elapsed_time = time.time() - start_time
        passed = sum(1 for t in self.test_results if t['passed'])
        total = len(self.test_results)
        percentage = (passed / total * 100) if total > 0 else 0

        print("="*60)
        print(f"📊 Test Summary: {passed}/{total} passed ({percentage:.1f}%)")
        print(f"⏱️  Total time: {elapsed_time:.2f}s")
        print("="*60 + "\n")

        return passed == total


if __name__ == "__main__":
    tester = XAISystemTester()

    try:
        all_passed = tester.run_all_tests()
        sys.exit(0 if all_passed else 1)
    except KeyboardInterrupt:
        print("\n⚠️  Tests interrupted by user")
        sys.exit(1)
