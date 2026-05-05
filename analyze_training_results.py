# analyze_training_results.py
import json
import pandas as pd
import matplotlib.pyplot as plt
import os

def analyze_results():
    print("📊 ANALYZING TRAINING RESULTS")
    print("=" * 50)
    
    # Load training report
    if os.path.exists('training_report.json'):
        with open('training_report.json', 'r') as f:
            report = json.load(f)
        
        print("🎯 TRAINING SUMMARY:")
        print(f"📈 Total images: {report['dataset_info']['total_images']}")
        print(f"⏱️  Training epochs: {report['dataset_info']['training_time']}")
        
        print("\n📊 CLASS DISTRIBUTION:")
        for category, count in report['dataset_info']['class_distribution'].items():
            print(f"   {category}: {count} images")
        
        print("\n✅ FINAL MODEL PERFORMANCE:")
        metrics = report['final_metrics']
        print(f"   Accuracy: {metrics['accuracy']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall: {metrics['recall']:.4f}")
        print(f"   AUC: {metrics['auc']:.4f}")
        print(f"   Loss: {metrics['loss']:.4f}")
        
        print("\n🏆 BEST EPOCH PERFORMANCE:")
        best = report['best_epoch']
        print(f"   Best Validation Accuracy: {best['val_accuracy']:.4f}")
        print(f"   Best Validation Loss: {best['val_loss']:.4f}")
    
    # Load training log
    if os.path.exists('oasis_training_log.csv'):
        df = pd.read_csv('oasis_training_log.csv')
        print(f"\n📈 TRAINING PROGRESS:")
        print(f"   Final epoch: {len(df)}")
        print(f"   Best val accuracy: {df['val_accuracy'].max():.4f}")
        print(f"   Best val loss: {df['val_loss'].min():.4f}")
    
    # Check generated files
    print(f"\n📁 GENERATED MODEL FILES:")
    files = [
        'oasis_best_model.keras',
        'oasis_final_model.keras', 
        'oasis_training_history.png',
        'confusion_matrix.png',
        'dataset_distribution.png',
        'training_report.json',
        'oasis_training_log.csv'
    ]
    
    for file in files:
        status = "✅ EXISTS" if os.path.exists(file) else "❌ MISSING"
        print(f"   {file}: {status}")

def suggest_next_steps(accuracy):
    """Suggest next steps based on model performance"""
    print(f"\n🎯 RECOMMENDATIONS:")
    
    if accuracy >= 0.85:
        print("   🏆 EXCELLENT performance! Ready for deployment.")
        print("   → Integrate with your Flask application")
        print("   → Deploy for real-world use")
        
    elif accuracy >= 0.75:
        print("   ✅ GOOD performance! Suitable for deployment.")
        print("   → Can be used in production")
        print("   → Consider fine-tuning for even better results")
        
    elif accuracy >= 0.65:
        print("   📊 MODERATE performance. Consider improvements:")
        print("   → Add more training data")
        print("   → Try different model architectures")
        print("   → Adjust hyperparameters")
        
    else:
        print("   ⚠️  Needs improvement:")
        print("   → Check data quality and balance")
        print("   → Consider data augmentation")
        print("   → Try different preprocessing techniques")
    
    print(f"\n🚀 IMMEDIATE NEXT STEPS:")
    print("   1. Integrate model with your Flask Alzheimer's detection system")
    print("   2. Test predictions on new MRI images")
    print("   3. Deploy the complete application")

if __name__ == "__main__":
    analyze_results()
    
    # Get accuracy for recommendations
    if os.path.exists('training_report.json'):
        with open('training_report.json', 'r') as f:
            report = json.load(f)
        accuracy = report['final_metrics']['accuracy']
        suggest_next_steps(accuracy)