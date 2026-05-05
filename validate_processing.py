# validate_processing.py
import os
import glob

def validate_processing():
    print("✅ VALIDATING OASIS PROCESSING RESULTS")
    print("=" * 50)
    
    processed_path = 'oasis_data/processed'
    
    if not os.path.exists(processed_path):
        print("❌ Processed folder not found!")
        return
    
    categories = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
    total_images = 0
    
    print("📊 Processed Images Summary:")
    for category in categories:
        category_path = os.path.join(processed_path, category)
        if os.path.exists(category_path):
            images = glob.glob(os.path.join(category_path, '*.png'))
            count = len(images)
            total_images += count
            print(f"   {category}: {count} images")
            
            # Show sample files
            if images:
                sample = os.path.basename(images[0])
                print(f"     Sample: {sample}")
        else:
            print(f"   {category}: NOT FOUND")
    
    print(f"\n📈 TOTAL PROCESSED IMAGES: {total_images}")
    
    if total_images > 0:
        print("\n🎯 Ready for training! You can run:")
        print("   python train_oasis_model_enhanced.py")
    else:
        print("\n❌ No images found. Check the processing step.")

if __name__ == "__main__":
    validate_processing()