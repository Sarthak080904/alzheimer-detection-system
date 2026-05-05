# detailed_diagnostic.py
import os
import glob

def detailed_diagnostic():
    base_path = 'oasis_data'
    
    print("🔍 DETAILED FOLDER DIAGNOSTIC")
    print("=" * 50)
    
    # Check if base path exists
    if not os.path.exists(base_path):
        print(f"❌ Base path '{base_path}' doesn't exist!")
        return
    
    print(f"📁 Base path: {os.path.abspath(base_path)}")
    print("\n📂 Folder Structure:")
    
    # Recursively list all files and folders
    for root, dirs, files in os.walk(base_path):
        level = root.replace(base_path, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}📁 {os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        for file in files[:10]:  # Show first 10 files
            print(f"{subindent}📄 {file}")
        if len(files) > 10:
            print(f"{subindent}... and {len(files) - 10} more files")
    
    print("\n" + "=" * 50)
    print("🔍 SPECIFIC FILE SEARCH:")
    
    # Look for demographics files with different names
    demo_patterns = [
        '**/*demographic*.csv',
        '**/*demographic*.xlsx', 
        '**/*clinical*.csv',
        '**/*clinical*.xlsx',
        '**/*OASIS*.csv',
        '**/*OASIS*.xlsx',
        '**/*.csv',  # All CSV files
        '**/*.xlsx', # All Excel files
    ]
    
    print("Searching for demographics files...")
    for pattern in demo_patterns:
        files = glob.glob(os.path.join(base_path, pattern), recursive=True)
        for file in files:
            print(f"✅ Found: {file}")
    
    # Look for MRI files with different extensions
    mri_patterns = [
        '**/*.nii.gz',
        '**/*.nii',
        '**/*.img',
        '**/*.hdr',
        '**/*.dcm',
        '**/*.dicom',
        '**/*.nrrd',
        '**/*.mgh',
        '**/*.mgz',
    ]
    
    print("\nSearching for MRI files...")
    mri_files = []
    for pattern in mri_patterns:
        files = glob.glob(os.path.join(base_path, pattern), recursive=True)
        mri_files.extend(files)
        for file in files:
            print(f"✅ Found: {file}")
    
    print(f"\n📊 SUMMARY:")
    print(f"Total MRI files found: {len(mri_files)}")
    
    # Check what's actually in the MRI_images folder
    mri_images_path = os.path.join(base_path, 'raw', 'MRI_images')
    if os.path.exists(mri_images_path):
        print(f"\n📁 Contents of {mri_images_path}:")
        for item in os.listdir(mri_images_path):
            item_path = os.path.join(mri_images_path, item)
            if os.path.isdir(item_path):
                print(f"  📁 {item}/")
                # Show first few files in subdirectories
                sub_files = os.listdir(item_path)[:3]
                for sub_file in sub_files:
                    print(f"    📄 {sub_file}")
                if len(os.listdir(item_path)) > 3:
                    print(f"    ... and {len(os.listdir(item_path)) - 3} more")
            else:
                print(f"  📄 {item}")
    else:
        print(f"\n❌ MRI_images folder not found at: {mri_images_path}")

if __name__ == "__main__":
    detailed_diagnostic()