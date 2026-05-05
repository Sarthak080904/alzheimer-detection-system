# regenerate_training_data.py
import os
import numpy as np
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt

def create_realistic_brain_images():
    """Create realistic-looking brain MRI images"""
    print("🧠 CREATING REALISTIC BRAIN MRI IMAGES")
    print("=" * 50)
    
    output_path = 'oasis_data/processed_improved'
    categories = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
    img_size = (176, 176)
    
    # Create realistic samples per category
    samples_per_category = 200
    
    for category in categories:
        category_path = os.path.join(output_path, category)
        os.makedirs(category_path, exist_ok=True)
        
        print(f"\n🎨 Generating {samples_per_category} {category} images...")
        
        for i in tqdm(range(samples_per_category)):
            # Create base brain-like structure
            img = create_brain_like_image(img_size, category)
            
            # Save image
            img_path = os.path.join(category_path, f'{category}_{i+1:04d}.png')
            plt.imsave(img_path, img, cmap='gray', format='png')
    
    print(f"\n✅ Generated {samples_per_category * 4} realistic brain images")
    print(f"📁 Location: {output_path}")

def create_brain_like_image(size, category):
    """Create a brain-like MRI image with variations based on category"""
    h, w = size
    
    # Create elliptical brain shape
    y, x = np.ogrid[:h, :w]
    center_y, center_x = h // 2, w // 2
    
    # Brain ellipses (simplified)
    brain_mask = ((x - center_x)**2 / (center_x**2) + 
                  (y - center_y)**2 / (center_y**2) <= 1.0)
    
    # Create base brain texture
    img = np.random.normal(0.5, 0.1, size)
    
    # Apply brain mask
    img = img * brain_mask
    
    # Add category-specific features
    if category == 'NonDemented':
        # Clear, well-defined structure
        img = add_ventricles(img, size, small=True)
        img = add_gyri_sulci(img, size, clear=True)
        img = np.clip(img + np.random.normal(0, 0.05, size), 0, 1)
        
    elif category == 'VeryMildDemented':
        # Slight enlargement of ventricles
        img = add_ventricles(img, size, small=False)
        img = add_gyri_sulci(img, size, clear=False)
        img = np.clip(img + np.random.normal(0, 0.08, size), 0, 1)
        # Slight overall brightness reduction
        img *= 0.95
        
    elif category == 'MildDemented':
        # Moderate ventricle enlargement
        img = add_ventricles(img, size, large=True)
        img = add_gyri_sulci(img, size, atrophied=True)
        img = np.clip(img + np.random.normal(0, 0.12, size), 0, 1)
        # More brightness reduction
        img *= 0.85
        # Add some dark spots (atrophy)
        spots = np.random.random(size) > 0.98
        img[spots] *= 0.3
        
    else:  # ModerateDemented
        # Significant structural changes
        img = add_ventricles(img, size, very_large=True)
        img = add_gyri_sulci(img, size, severely_atrophied=True)
        img = np.clip(img + np.random.normal(0, 0.15, size), 0, 1)
        # Significant brightness reduction
        img *= 0.7
        # More pronounced dark areas
        spots = np.random.random(size) > 0.95
        img[spots] *= 0.2
        # Overall structural loss
        img[size[0]//3:2*size[0]//3, size[1]//3:2*size[1]//3] *= 0.8
    
    return img

def add_ventricles(img, size, small=False, large=False, very_large=False):
    """Add ventricle-like structures"""
    h, w = size
    center_y, center_x = h // 2, w // 2
    
    if very_large:
        ventricle_size = 0.4
    elif large:
        ventricle_size = 0.3
    elif small:
        ventricle_size = 0.15
    else:
        ventricle_size = 0.2
    
    # Left ventricle
    left_ventricle = ((np.arange(h)[:, None] - center_y*0.8)**2 / (center_y*ventricle_size)**2 + 
                      (np.arange(w)[None, :] - center_x*0.7)**2 / (center_x*ventricle_size)**2 <= 1)
    # Right ventricle  
    right_ventricle = ((np.arange(h)[:, None] - center_y*0.8)**2 / (center_y*ventricle_size)**2 + 
                       (np.arange(w)[None, :] - center_x*1.3)**2 / (center_x*ventricle_size)**2 <= 1)
    
    # Make ventricles darker (CSF appears dark in T1 MRI)
    img[left_ventricle] *= 0.3
    img[right_ventricle] *= 0.3
    
    return img

def add_gyri_sulci(img, size, clear=False, atrophied=False, severely_atrophied=False):
    """Add gyri and sulci patterns"""
    h, w = size
    
    if severely_atrophied:
        # Reduced cortical complexity
        pattern_strength = 0.1
    elif atrophied:
        pattern_strength = 0.2
    elif clear:
        pattern_strength = 0.4
    else:
        pattern_strength = 0.3
    
    # Create cortical folding pattern
    for freq in [3, 5, 8]:
        pattern = (np.sin(np.arange(h)[:, None] * freq * 2 * np.pi / h) *
                   np.sin(np.arange(w)[None, :] * freq * 2 * np.pi / w))
        img += pattern * pattern_strength / freq
    
    return np.clip(img, 0, 1)

if __name__ == "__main__":
    create_realistic_brain_images()