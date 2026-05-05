# cleanup_old_data.py
import os
import shutil

def cleanup_old_data():
    print("🧹 CLEANING UP OLD PROCESSED DATA")
    print("=" * 50)
    
    processed_path = 'oasis_data/processed'
    
    if os.path.exists(processed_path):
        print(f"📁 Found old processed data at: {processed_path}")
        print("🗑️  Deleting...")
        
        shutil.rmtree(processed_path)
        print("✅ Successfully deleted old processed data!")
    else:
        print("✅ No old processed data found - already clean!")
    
    # Also check for the new improved data
    improved_path = 'oasis_data/processed_improved'
    if os.path.exists(improved_path):
        print(f"📁 Found improved data at: {improved_path}")
    else:
        print("📁 Improved data not found yet - will be created")

if __name__ == "__main__":
    cleanup_old_data()