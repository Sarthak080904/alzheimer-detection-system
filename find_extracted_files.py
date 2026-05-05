# find_extracted_files.py
import os
import glob

def find_actual_files():
    print("🔍 FINDING EXTRACTED OASIS FILES")
    print("=" * 50)
    
    # Check what's in your MRI_images folder after extraction
    mri_base = 'oasis_data/raw/MRI_images'
    
    print("📁 Current MRI_images structure:")
    for root, dirs, files in os.walk(mri_base):
        level = root.replace(mri_base, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}📁 {os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        
        # Show files and subdirectories
        for file in files[:10]:  # Show first 10 files
            print(f"{subindent}📄 {file}")
        if len(files) > 10:
            print(f"{subindent}... and {len(files) - 10} more files")
        
        for dir in dirs:
            dir_path = os.path.join(root, dir)
            dir_files = glob.glob(os.path.join(dir_path, '**', '*'), recursive=True)
            print(f"{subindent}📁 {dir}/ ({len(dir_files)} items)")
    
    # Look for specific file types
    print("\n🔎 Searching for specific file types:")
    
    # Look for NIfTI files
    nifti_files = glob.glob(os.path.join(mri_base, '**', '*.nii.gz'), recursive=True)
    nifti_files.extend(glob.glob(os.path.join(mri_base, '**', '*.nii'), recursive=True))
    print(f"🧠 NIfTI files: {len(nifti_files)}")
    
    # Look for DICOM files
    dicom_files = glob.glob(os.path.join(mri_base, '**', '*.dcm'), recursive=True)
    print(f"📊 DICOM files: {len(dicom_files)}")
    
    # Look for Analyze files
    analyze_files = glob.glob(os.path.join(mri_base, '**', '*.img'), recursive=True)
    analyze_files.extend(glob.glob(os.path.join(mri_base, '**', '*.hdr'), recursive=True))
    print(f"📈 Analyze files: {len(analyze_files)}")
    
    # Look for any image files
    image_files = glob.glob(os.path.join(mri_base, '**', '*.jpg'), recursive=True)
    image_files.extend(glob.glob(os.path.join(mri_base, '**', '*.png'), recursive=True))
    image_files.extend(glob.glob(os.path.join(mri_base, '**', '*.jpeg'), recursive=True))
    print(f"🖼️  Image files: {len(image_files)}")
    
    # Show sample files
    if nifti_files:
        print("\n📋 Sample NIfTI files:")
        for file in nifti_files[:5]:
            print(f"  📄 {os.path.basename(file)}")
    
    if dicom_files:
        print("\n📋 Sample DICOM files:")
        for file in dicom_files[:5]:
            print(f"  📄 {os.path.basename(file)}")
    
    return {
        'nifti_files': nifti_files,
        'dicom_files': dicom_files,
        'analyze_files': analyze_files,
        'image_files': image_files
    }

def check_demographics_files():
    """Check what demographics files you have"""
    print("\n📊 Checking demographics files...")
    
    demo_files = glob.glob('oasis_data/raw/**/*.csv', recursive=True)
    demo_files.extend(glob.glob('oasis_data/raw/**/*.xlsx', recursive=True))
    demo_files.extend(glob.glob('oasis_data/raw/**/*.txt', recursive=True))
    
    print(f"Found {len(demo_files)} demographics files:")
    for file in demo_files:
        print(f"  📄 {file}")
    
    return demo_files

if __name__ == "__main__":
    mri_files = find_actual_files()
    demo_files = check_demographics_files()
    
    print(f"\n📊 SUMMARY:")
    print(f"Total MRI files found: {len(mri_files['nifti_files']) + len(mri_files['dicom_files']) + len(mri_files['analyze_files'])}")
    print(f"Total demographics files: {len(demo_files)}")
    
    if not any(mri_files.values()):
        print("\n❌ No MRI files found in extracted data!")
        print("Please make sure you've extracted the OASIS archives to:")
        print("oasis_data/raw/MRI_images/")