# oasis_custom_processor.py
import pandas as pd
import numpy as np
import os
import glob
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
import nibabel as nib

class CustomOASISProcessor:
    def __init__(self, base_path='oasis_data'):
        self.base_path = base_path
        self.raw_path = os.path.join(base_path, 'raw')
        self.processed_path = os.path.join(base_path, 'processed')
        
        # Create processed directory
        os.makedirs(self.processed_path, exist_ok=True)
    
    def load_demographics_data(self):
        """Load OASIS1 and OASIS2 demographics data"""
        print("📊 Loading demographics data...")
        
        oasis1_path = os.path.join(self.raw_path, 'OAS1', 'OASIS1_demographics.csv')
        oasis2_path = os.path.join(self.raw_path, 'OAS2', 'OASIS2_demographics.csv')
        
        # Load data
        oasis1_df = pd.read_csv(oasis1_path)
        oasis2_df = pd.read_csv(oasis2_path)
        
        print(f"✅ OASIS-1: {oasis1_df.shape} records")
        print(f"✅ OASIS-2: {oasis2_df.shape} records")
        
        # Add dataset identifiers
        oasis1_df['dataset'] = 'OASIS-1'
        oasis2_df['dataset'] = 'OASIS-2'
        
        # Combine datasets
        combined_df = pd.concat([oasis1_df, oasis2_df], ignore_index=True)
        
        return combined_df
    
    def extract_alzheimer_categories(self, demographics_df):
        """Extract Alzheimer's categories from demographics data"""
        print("🔍 Extracting Alzheimer's categories...")
        
        # OASIS datasets typically have CDR (Clinical Dementia Rating)
        # CDR scores: 0 = No dementia, 0.5 = Very Mild, 1 = Mild, 2 = Moderate
        
        # Check available columns
        print("Available columns in demographics:", demographics_df.columns.tolist())
        
        # Look for CDR column (common in OASIS datasets)
        cdr_column = None
        for col in demographics_df.columns:
            if 'cdr' in col.lower() or 'dementia' in col.lower() or 'diagnosis' in col.lower():
                cdr_column = col
                break
        
        if cdr_column:
            print(f"✅ Using column '{cdr_column}' for Alzheimer's classification")
            
            def map_cdr_to_category(cdr_score):
                if cdr_score == 0:
                    return 'NonDemented'
                elif cdr_score == 0.5:
                    return 'VeryMildDemented'
                elif cdr_score == 1:
                    return 'MildDemented'
                elif cdr_score >= 2:
                    return 'ModerateDemented'
                else:
                    return 'Unknown'
            
            demographics_df['alzheimer_category'] = demographics_df[cdr_column].apply(map_cdr_to_category)
            
        else:
            print("❌ No CDR column found. Using sample categories for demonstration.")
            # Create sample categories based on available data
            if 'age' in demographics_df.columns:
                # Simple heuristic: older age -> higher probability of dementia
                demographics_df['alzheimer_category'] = pd.cut(
                    demographics_df['age'],
                    bins=[0, 65, 75, 85, 100],
                    labels=['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
                )
            else:
                # Random assignment as fallback
                categories = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
                demographics_df['alzheimer_category'] = np.random.choice(
                    categories, len(demographics_df), p=[0.3, 0.4, 0.2, 0.1]
                )
        
        # Print distribution
        category_counts = demographics_df['alzheimer_category'].value_counts()
        print("\n📊 Alzheimer's Category Distribution:")
        for category, count in category_counts.items():
            print(f"   {category}: {count} subjects")
        
        return demographics_df
    
    def find_mri_files(self):
        """Find MRI files in the directory structure"""
        print("\n🔍 Searching for MRI files...")
        
        mri_base = os.path.join(self.raw_path, 'MRI_images')
        
        # Look for .nii.gz files in various possible locations
        mri_patterns = [
            os.path.join(mri_base, '**', '*.nii.gz'),
            os.path.join(mri_base, 'OAS1', '**', '*.nii.gz'),
            os.path.join(mri_base, 'OAS2', '**', '*.nii.gz'),
            os.path.join(mri_base, '**', '*.nii'),
        ]
        
        mri_files = []
        for pattern in mri_patterns:
            files = glob.glob(pattern, recursive=True)
            mri_files.extend(files)
        
        print(f"✅ Found {len(mri_files)} MRI files")
        
        if len(mri_files) == 0:
            print("""
            ❌ No MRI files found! 
            
            Please ensure you've:
            1. Downloaded MRI data from OASIS website
            2. Extracted the files to: oasis_data/raw/MRI_images/
            
            Expected structure:
            oasis_data/raw/MRI_images/
            ├── OAS1/
            │   ├── OAS1_0001_MR1/
            │   │   └── *.nii.gz
            │   └── ...
            └── OAS2/
                ├── OAS2_0001_MR1/
                │   └── *.nii.gz
                └── ...
            """)
        
        return mri_files
    
    def extract_subject_id(self, filepath):
        """Extract subject ID from filepath"""
        filename = os.path.basename(filepath)
        
        # Common OASIS patterns
        if 'OAS1' in filename:
            parts = filename.split('_')
            return f"OAS1_{parts[1]}" if len(parts) > 1 else filename
        elif 'OAS2' in filename:
            parts = filename.split('_')
            return f"OAS2_{parts[1]}" if len(parts) > 1 else filename
        else:
            # Try to extract from directory structure
            dir_parts = filepath.split(os.sep)
            for part in dir_parts:
                if 'OAS1' in part or 'OAS2' in part:
                    return part
            return os.path.splitext(os.path.splitext(filename)[0])[0]
    
    def process_mri_images(self, demographics_df, output_size=(176, 176)):
        """Process MRI images and link with clinical data"""
        mri_files = self.find_mri_files()
        
        if len(mri_files) == 0:
            print("❌ No MRI files to process. Creating sample structure...")
            self.create_sample_images(demographics_df, output_size)
            return
        
        print(f"\n🔄 Processing {len(mri_files)} MRI files...")
        
        processed_count = 0
        subject_map = {}
        
        for mri_file in tqdm(mri_files, desc="Converting MRI to images"):
            try:
                # Extract subject ID
                subject_id = self.extract_subject_id(mri_file)
                
                # Find subject in demographics
                subject_data = demographics_df[
                    demographics_df['ID'].str.contains(subject_id.replace('_', '')) | 
                    demographics_df['ID'].str.contains(subject_id)
                ]
                
                if subject_data.empty:
                    # Try alternative ID matching
                    alt_id = subject_id.replace('OAS1_', '').replace('OAS2_', '')
                    subject_data = demographics_df[
                        demographics_df['ID'].str.contains(alt_id)
                    ]
                
                if not subject_data.empty:
                    category = subject_data.iloc[0]['alzheimer_category']
                    self.convert_mri_to_image(mri_file, subject_id, category, output_size)
                    processed_count += 1
                    
                    # Track processed subjects
                    if subject_id not in subject_map:
                        subject_map[subject_id] = category
                
            except Exception as e:
                print(f"❌ Error processing {mri_file}: {e}")
                continue
        
        print(f"✅ Successfully processed {processed_count} MRI scans")
        print(f"✅ Unique subjects processed: {len(subject_map)}")
        
        # Save processing log
        processing_log = pd.DataFrame({
            'subject_id': list(subject_map.keys()),
            'category': list(subject_map.values())
        })
        processing_log.to_csv(os.path.join(self.processed_path, 'processing_log.csv'), index=False)
    
    def convert_mri_to_image(self, mri_path, subject_id, category, output_size):
        """Convert single MRI file to PNG image"""
        try:
            # Load NIfTI file
            img = nib.load(mri_path)
            data = img.get_fdata()
            
            # Preprocess MRI data
            processed_data = self.preprocess_mri_data(data, output_size)
            
            # Create output directory
            output_dir = os.path.join(self.processed_path, category)
            os.makedirs(output_dir, exist_ok=True)
            
            # Save as PNG
            output_filename = f"{subject_id}.png"
            output_path = os.path.join(output_dir, output_filename)
            
            plt.imsave(output_path, processed_data, cmap='gray', format='png')
            
            return output_path
            
        except Exception as e:
            print(f"❌ Error converting {mri_path}: {e}")
            return None
    
    def preprocess_mri_data(self, data, output_size):
        """Preprocess MRI data - normalize and select optimal slice"""
        # Normalize to 0-1
        data = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-8)
        
        # Select middle axial slice (usually most informative)
        if len(data.shape) == 3:
            middle_slice = data.shape[2] // 2
            slice_data = data[:, :, middle_slice]
        else:
            slice_data = data
        
        # Resize to target size
        if slice_data.shape != output_size:
            slice_data = cv2.resize(slice_data, output_size)
        
        return slice_data
    
    def create_sample_images(self, demographics_df, output_size):
        """Create sample images for testing when no MRI data is available"""
        print("🔄 Creating sample images for testing...")
        
        categories = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
        
        for category in categories:
            category_subjects = demographics_df[demographics_df['alzheimer_category'] == category]
            
            output_dir = os.path.join(self.processed_path, category)
            os.makedirs(output_dir, exist_ok=True)
            
            for _, subject in category_subjects.iterrows():
                # Create sample image (gradient based on category)
                subject_id = subject.get('ID', f"Sample_{category}_{_}")
                
                # Create different patterns for different categories
                if category == 'NonDemented':
                    img = np.random.normal(0.5, 0.1, output_size)
                elif category == 'VeryMildDemented':
                    img = np.random.normal(0.4, 0.15, output_size)
                elif category == 'MildDemented':
                    img = np.random.normal(0.3, 0.2, output_size)
                else:  # ModerateDemented
                    img = np.random.normal(0.2, 0.25, output_size)
                
                # Ensure values are in [0,1]
                img = np.clip(img, 0, 1)
                
                # Save image
                output_path = os.path.join(output_dir, f"{subject_id}.png")
                plt.imsave(output_path, img, cmap='gray', format='png')
        
        print("✅ Created sample images for all categories")
    
    def create_dataset_summary(self, demographics_df):
        """Create comprehensive dataset summary"""
        print("\n" + "="*60)
        print("📊 OASIS DATASET SUMMARY")
        print("="*60)
        
        print(f"Total Subjects: {len(demographics_df)}")
        print(f"OASIS-1 Subjects: {len(demographics_df[demographics_df['dataset'] == 'OASIS-1'])}")
        print(f"OASIS-2 Subjects: {len(demographics_df[demographics_df['dataset'] == 'OASIS-2'])}")
        
        if 'age' in demographics_df.columns:
            print(f"\nAge Distribution:")
            print(f"  Min: {demographics_df['age'].min()}, Max: {demographics_df['age'].max()}")
            print(f"  Mean: {demographics_df['age'].mean():.1f} ± {demographics_df['age'].std():.1f}")
        
        if 'gender' in demographics_df.columns:
            print(f"\nGender Distribution:")
            gender_counts = demographics_df['gender'].value_counts()
            for gender, count in gender_counts.items():
                print(f"  {gender}: {count}")
        
        print(f"\nAlzheimer's Category Distribution:")
        category_counts = demographics_df['alzheimer_category'].value_counts()
        for category, count in category_counts.items():
            percentage = (count / len(demographics_df)) * 100
            print(f"  {category}: {count} subjects ({percentage:.1f}%)")
        
        print("="*60)

def main():
    """Main execution function"""
    print("🚀 OASIS Data Preprocessing Pipeline")
    print("="*50)
    
    # Initialize processor
    processor = CustomOASISProcessor()
    
    # Load demographics data
    demographics_df = processor.load_demographics_data()
    
    # Extract Alzheimer's categories
    demographics_df = processor.extract_alzheimer_categories(demographics_df)
    
    # Process MRI images
    processor.process_mri_images(demographics_df)
    
    # Create summary
    processor.create_dataset_summary(demographics_df)
    
    # Save processed data
    demographics_df.to_csv('oasis_processed_demographics.csv', index=False)
    
    print("\n✅ OASIS data preprocessing completed!")
    print(f"📁 Processed images saved in: {processor.processed_path}")
    print(f"📊 Clinical data saved as: oasis_processed_demographics.csv")

if __name__ == "__main__":
    main()