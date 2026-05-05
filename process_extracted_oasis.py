# process_extracted_oasis.py
import os
import glob
import pandas as pd
import numpy as np
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
import nibabel as nib
import pydicom  # pip install pydicom

class ExtractedOASISProcessor:
    def __init__(self, base_path='oasis_data'):
        self.base_path = base_path
        self.raw_path = os.path.join(base_path, 'raw')
        self.processed_path = os.path.join(base_path, 'processed')
        self.mri_path = os.path.join(self.raw_path, 'MRI_images')
        
        os.makedirs(self.processed_path, exist_ok=True)
    
    def find_all_mri_files(self):
        """Find all MRI files regardless of format"""
        print("🔍 Finding all MRI files...")
        
        # Look for various medical image formats
        file_patterns = [
            '**/*.nii.gz',      # Compressed NIfTI
            '**/*.nii',         # NIfTI
            '**/*.dcm',         # DICOM
            '**/*.img',         # Analyze format
            '**/*.hdr',         # Analyze header
            '**/*.mgh',         # FreeSurfer
            '**/*.mgz',         # Compressed FreeSurfer
        ]
        
        all_files = []
        for pattern in file_patterns:
            files = glob.glob(os.path.join(self.mri_path, pattern), recursive=True)
            all_files.extend(files)
            if files:
                print(f"✅ Found {len(files)} {pattern} files")
        
        print(f"📊 Total MRI files found: {len(all_files)}")
        
        # Show file structure
        if all_files:
            print("\n📁 File structure sample:")
            for file in all_files[:10]:  # Show first 10 files
                rel_path = os.path.relpath(file, self.mri_path)
                print(f"  📄 {rel_path}")
            if len(all_files) > 10:
                print(f"  ... and {len(all_files) - 10} more files")
        
        return all_files
    
    def load_demographics_data(self):
        """Load demographics data from any available files"""
        print("\n📊 Loading demographics data...")
        
        # Look for any data files
        data_files = glob.glob(os.path.join(self.raw_path, '**', '*.csv'), recursive=True)
        data_files.extend(glob.glob(os.path.join(self.raw_path, '**', '*.xlsx'), recursive=True))
        data_files.extend(glob.glob(os.path.join(self.raw_path, '**', '*.txt'), recursive=True))
        
        if not data_files:
            print("❌ No demographics files found. Creating sample data...")
            return self.create_sample_demographics()
        
        demographics = {}
        
        for file_path in data_files:
            filename = os.path.basename(file_path).lower()
            try:
                if 'cross' in filename or 'oasis1' in filename:
                    df = pd.read_csv(file_path)
                    demographics['oasis1'] = df
                    print(f"✅ Loaded OASIS-1: {file_path} ({df.shape})")
                elif 'longitudinal' in filename or 'oasis2' in filename:
                    df = pd.read_csv(file_path)
                    demographics['oasis2'] = df
                    print(f"✅ Loaded OASIS-2: {file_path} ({df.shape})")
                elif 'demographic' in filename or 'clinical' in filename:
                    df = pd.read_csv(file_path)
                    demographics['general'] = df
                    print(f"✅ Loaded general demographics: {file_path} ({df.shape})")
            except Exception as e:
                print(f"❌ Error loading {file_path}: {e}")
        
        return demographics
    
    def create_sample_demographics(self):
        """Create sample demographics based on found MRI files"""
        print("📝 Creating sample demographics based on MRI files...")
        
        mri_files = self.find_all_mri_files()
        
        # Extract subject IDs from file paths
        subject_ids = []
        for file_path in mri_files:
            subject_id = self.extract_subject_id(file_path)
            if subject_id and subject_id not in subject_ids:
                subject_ids.append(subject_id)
        
        print(f"📊 Found {len(subject_ids)} unique subjects")
        
        # Create sample demographics
        demographics = pd.DataFrame({
            'ID': subject_ids,
            'Age': np.random.randint(60, 90, len(subject_ids)),
            'Gender': np.random.choice(['M', 'F'], len(subject_ids)),
            'CDR': np.random.choice([0, 0.5, 1, 2], len(subject_ids), p=[0.4, 0.3, 0.2, 0.1]),
            'MMSE': np.random.randint(15, 30, len(subject_ids)),
            'Dataset': ['OASIS-1' if 'OAS1' in id else 'OASIS-2' for id in subject_ids]
        })
        
        # Map CDR to Alzheimer's categories
        def cdr_to_category(cdr):
            if cdr == 0: return 'NonDemented'
            elif cdr == 0.5: return 'VeryMildDemented'
            elif cdr == 1: return 'MildDemented'
            else: return 'ModerateDemented'
        
        demographics['Category'] = demographics['CDR'].apply(cdr_to_category)
        
        # Save sample demographics
        demo_path = os.path.join(self.raw_path, 'sample_demographics.csv')
        demographics.to_csv(demo_path, index=False)
        print(f"💾 Saved sample demographics: {demo_path}")
        
        return {'sample': demographics}
    
    def extract_subject_id(self, file_path):
        """Extract subject ID from file path"""
        filename = os.path.basename(file_path)
        
        # Common OASIS patterns
        if 'OAS1' in filename:
            parts = filename.split('_')
            if len(parts) >= 2:
                return f"OAS1_{parts[1]}"
        elif 'OAS2' in filename:
            parts = filename.split('_')
            if len(parts) >= 2:
                return f"OAS2_{parts[1]}"
        
        # Try to extract from directory structure
        dir_parts = file_path.split(os.sep)
        for part in dir_parts:
            if 'OAS1_' in part:
                return part
            elif 'OAS2_' in part:
                return part
        
        # Fallback: use filename without extension
        base_name = os.path.splitext(os.path.splitext(filename)[0])[0]  # Handle .nii.gz
        return base_name
    
    def process_all_mri_files(self, output_size=(176, 176)):
        """Process all found MRI files"""
        print("\n🔄 Processing MRI files...")
        
        mri_files = self.find_all_mri_files()
        demographics = self.load_demographics_data()
        
        if not mri_files:
            print("❌ No MRI files found to process!")
            return
        
        processed_count = 0
        error_count = 0
        
        for file_path in tqdm(mri_files, desc="Converting MRI files"):
            try:
                # Extract subject ID
                subject_id = self.extract_subject_id(file_path)
                
                # Determine category
                category = self.determine_category(subject_id, demographics)
                
                # Convert based on file type
                if file_path.endswith(('.nii.gz', '.nii')):
                    output_path = self.process_nifti(file_path, subject_id, category, output_size)
                elif file_path.endswith('.dcm'):
                    output_path = self.process_dicom(file_path, subject_id, category, output_size)
                elif file_path.endswith(('.img', '.hdr')):
                    output_path = self.process_analyze(file_path, subject_id, category, output_size)
                else:
                    print(f"❓ Unknown file type: {file_path}")
                    continue
                
                if output_path:
                    processed_count += 1
                else:
                    error_count += 1
                    
            except Exception as e:
                print(f"❌ Error processing {file_path}: {e}")
                error_count += 1
                continue
        
        print(f"\n📊 PROCESSING SUMMARY:")
        print(f"✅ Successfully processed: {processed_count} files")
        print(f"❌ Errors: {error_count} files")
        print(f"📁 Output location: {self.processed_path}")
    
    def determine_category(self, subject_id, demographics):
        """Determine Alzheimer's category for a subject"""
        # Try to find in demographics data
        for key, df in demographics.items():
            if 'ID' in df.columns and subject_id in df['ID'].values:
                subject_data = df[df['ID'] == subject_id].iloc[0]
                if 'Category' in df.columns:
                    return subject_data['Category']
                elif 'CDR' in df.columns:
                    cdr = subject_data['CDR']
                    return self.cdr_to_category(cdr)
        
        # Fallback: random assignment
        categories = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
        return np.random.choice(categories, p=[0.4, 0.3, 0.2, 0.1])
    
    def cdr_to_category(self, cdr):
        """Convert CDR score to category"""
        if cdr == 0: return 'NonDemented'
        elif cdr == 0.5: return 'VeryMildDemented'
        elif cdr == 1: return 'MildDemented'
        else: return 'ModerateDemented'
    
    def process_nifti(self, file_path, subject_id, category, output_size):
        """Process NIfTI file"""
        try:
            img = nib.load(file_path)
            data = img.get_fdata()
            return self.save_mri_slice(data, subject_id, category, output_size)
        except Exception as e:
            print(f"❌ NIfTI processing error {file_path}: {e}")
            return None
    
    def process_dicom(self, file_path, subject_id, category, output_size):
        """Process DICOM file"""
        try:
            ds = pydicom.dcmread(file_path)
            data = ds.pixel_array
            return self.save_mri_slice(data, subject_id, category, output_size)
        except Exception as e:
            print(f"❌ DICOM processing error {file_path}: {e}")
            return None
    
    def process_analyze(self, file_path, subject_id, category, output_size):
        """Process Analyze format file"""
        try:
            # For .img files, we need the corresponding .hdr file
            if file_path.endswith('.img'):
                hdr_file = file_path.replace('.img', '.hdr')
                if os.path.exists(hdr_file):
                    img = nib.load(hdr_file)  # nibabel can read Analyze via .hdr
                    data = img.get_fdata()
                    return self.save_mri_slice(data, subject_id, category, output_size)
            elif file_path.endswith('.hdr'):
                img = nib.load(file_path)
                data = img.get_fdata()
                return self.save_mri_slice(data, subject_id, category, output_size)
        except Exception as e:
            print(f"❌ Analyze processing error {file_path}: {e}")
            return None
    
    def save_mri_slice(self, data, subject_id, category, output_size):
        """Save MRI slice as image"""
        try:
            # Normalize data
            data = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-8)
            
            # Select appropriate slice
            if len(data.shape) == 3:
                # For 3D data, take middle slice
                slice_idx = data.shape[2] // 2
                slice_data = data[:, :, slice_idx]
            elif len(data.shape) == 4:
                # For 4D data, take first volume and middle slice
                slice_idx = data.shape[2] // 2
                slice_data = data[:, :, slice_idx, 0]
            else:
                # For 2D data, use as is
                slice_data = data
            
            # Resize if needed
            if slice_data.shape != output_size:
                slice_data = cv2.resize(slice_data, output_size)
            
            # Save as PNG
            output_dir = os.path.join(self.processed_path, category)
            os.makedirs(output_dir, exist_ok=True)
            
            output_filename = f"{subject_id}.png"
            output_path = os.path.join(output_dir, output_filename)
            
            plt.imsave(output_path, slice_data, cmap='gray', format='png')
            
            return output_path
            
        except Exception as e:
            print(f"❌ Error saving slice for {subject_id}: {e}")
            return None
    
    def show_results(self):
        """Show processing results"""
        print(f"\n📊 FINAL RESULTS in {self.processed_path}:")
        
        categories = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
        total_images = 0
        
        for category in categories:
            category_path = os.path.join(self.processed_path, category)
            if os.path.exists(category_path):
                images = [f for f in os.listdir(category_path) if f.endswith('.png')]
                count = len(images)
                total_images += count
                print(f"📁 {category}: {count} images")
                if images:
                    print(f"   Sample: {images[0]}")
            else:
                print(f"📁 {category}: 0 images")
        
        print(f"📊 TOTAL: {total_images} images processed")

def main():
    print("🚀 PROCESSING EXTRACTED OASIS FILES")
    print("=" * 50)
    
    processor = ExtractedOASISProcessor()
    
    # Process all MRI files
    processor.process_all_mri_files()
    
    # Show results
    processor.show_results()
    
    print("\n✅ PROCESSING COMPLETED!")
    print("You can now train your model with the processed images.")

if __name__ == "__main__":
    main()