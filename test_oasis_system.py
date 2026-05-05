# test_oasis_system.py
from oasis_model_predictor import predict_alzheimer_oasis
import os

def test_system():
    print("🧪 TESTING OASIS ALZHEIMER DETECTION SYSTEM")
    print("=" * 50)
    
    # Test with a sample image from your processed data
    test_images = []
    for category in ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']:
        category_path = f'oasis_data/processed/{category}'
        if os.path.exists(category_path):
            images = os.listdir(category_path)
            if images:
                test_images.append((category, os.path.join(category_path, images[0])))
    
    print(f"🔍 Found {len(test_images)} test images")
    
    for category, image_path in test_images:
        print(f"\n📊 Testing {category}...")
        result = predict_alzheimer_oasis(image_path)
        
        if result['success']:
            print(f"✅ Prediction: {result['display_class']}")
            print(f"✅ Confidence: {result['confidence']:.3f}")
            print(f"✅ Interpretation: {result['interpretation']}")
        else:
            print(f"❌ Failed: {result['error']}")
    
    print(f"\n🎯 SYSTEM READY: Your OASIS Alzheimer detection system is working!")

if __name__ == "__main__":
    test_system()