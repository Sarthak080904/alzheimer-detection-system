# check_data_quality.py
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def check_image_quality():
    print("🔍 CHECKING IMAGE QUALITY")
    print("=" * 50)
    
    processed_path = 'oasis_data/processed'
    categories = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
    
    for category in categories:
        category_path = os.path.join(processed_path, category)
        if os.path.exists(category_path):
            images = [f for f in os.listdir(category_path) if f.endswith('.png')][:5]  # Check first 5
            
            print(f"\n📊 {category} - Sample Analysis:")
            for img_name in images:
                img_path = os.path.join(category_path, img_name)
                try:
                    # Check with PIL
                    img_pil = Image.open(img_path)
                    img_array = np.array(img_pil)
                    
                    print(f"  {img_name}:")
                    print(f"    Size: {img_array.shape}")
                    print(f"    Range: [{img_array.min()}, {img_array.max()}]")
                    print(f"    Mean: {img_array.mean():.1f}, Std: {img_array.std():.1f}")
                    
                    # Check if image is all zeros or all same value
                    if img_array.std() < 1.0:
                        print(f"    ⚠️  LOW VARIANCE - image might be blank/corrupted")
                    if np.all(img_array == img_array[0,0,0]):
                        print(f"    ❌ CONSTANT IMAGE - all pixels have same value")
                        
                except Exception as e:
                    print(f"    ❌ Error loading {img_name}: {e}")
    
    # Visualize samples from each category
    print(f"\n👀 VISUALIZING SAMPLE IMAGES:")
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    
    for i, category in enumerate(categories):
        category_path = os.path.join(processed_path, category)
        if os.path.exists(category_path):
            images = [f for f in os.listdir(category_path) if f.endswith('.png')]
            if images:
                img_path = os.path.join(category_path, images[0])
                try:
                    img = cv2.imread(img_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    axes[0, i].imshow(img)
                    axes[0, i].set_title(f'{category}\n{images[0]}')
                    axes[0, i].axis('off')
                    
                    # Show histogram
                    axes[1, i].hist(img.ravel(), bins=50, alpha=0.7)
                    axes[1, i].set_title('Pixel Distribution')
                    axes[1, i].set_xlabel('Pixel Value')
                    axes[1, i].set_ylabel('Frequency')
                    
                except Exception as e:
                    print(f"Error visualizing {category}: {e}")
    
    plt.tight_layout()
    plt.savefig('data_quality_check.png', dpi=150, bbox_inches='tight')
    plt.show()

def check_file_sizes():
    """Check if files have reasonable sizes"""
    print(f"\n📏 CHECKING FILE SIZES:")
    processed_path = 'oasis_data/processed'
    
    for category in ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']:
        category_path = os.path.join(processed_path, category)
        if os.path.exists(category_path):
            images = [f for f in os.listdir(category_path) if f.endswith('.png')][:3]
            sizes = []
            for img_name in images:
                img_path = os.path.join(category_path, img_name)
                size_kb = os.path.getsize(img_path) / 1024
                sizes.append(size_kb)
                print(f"  {category}/{img_name}: {size_kb:.1f} KB")
            
            if sizes:
                avg_size = np.mean(sizes)
                if avg_size < 10:  # Less than 10KB is suspicious
                    print(f"  ⚠️  SUSPICIOUS: Very small file sizes (< 10KB)")

if __name__ == "__main__":
    check_image_quality()
    check_file_sizes()