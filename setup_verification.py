# setup_verification.py
import os
import glob

def verify_oasis_setup():
    base_path = 'oasis_data'
    
    print("🔍 Verifying OASIS setup...")
    
    # Check demographics files
    oasis1_demo = os.path.join(base_path, 'raw', 'OAS1', 'OASIS1_demographics.csv')
    oasis2_demo = os.path.join(base_path, 'raw', 'OAS2', 'OASIS2_demographics.csv')
    
    print(f"OASIS1 demographics: {'✅' if os.path.exists(oasis1_demo) else '❌'}")
    print(f"OASIS2 demographics: {'✅' if os.path.exists(oasis2_demo) else '❌'}")
    
    # Check MRI files
    mri_files = glob.glob(os.path.join(base_path, 'raw', 'MRI_images', '**', '*.nii.gz'), recursive=True)
    print(f"MRI files found: {len(mri_files)}")
    
    if len(mri_files) > 0:
        print("Sample MRI files:")
        for file in mri_files[:3]:  # Show first 3 files
            print(f"  📄 {os.path.basename(file)}")
    
    # Recommendations
    print("\n📋 RECOMMENDATIONS:")
    if len(mri_files) == 0:
        print("1. Download MRI data from OASIS website")
        print("2. Extract to: oasis_data/raw/MRI_images/")
        print("3. Expected: .nii.gz files in OAS1/ and OAS2/ folders")
    else:
        print("✅ Setup looks good! Run the custom processor.")

if __name__ == "__main__":
    verify_oasis_setup()