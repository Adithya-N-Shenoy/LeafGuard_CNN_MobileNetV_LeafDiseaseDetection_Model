import os
import shutil
from pathlib import Path
import random

def create_test_dataset_structure():
    """Create the folder structure for test dataset with 11 classes"""
    
    test_dir = Path('test_dataset')
    test_dir.mkdir(exist_ok=True)
    
    classes = [
        'Pepper__bell___Bacterial_spot',
        'Pepper__bell___healthy', 
        'Potato___Early_blight',
        'Potato___Late_blight',
        'Potato___healthy',
        'Tomato_Bacterial_spot',
        'Tomato_Early_blight',
        'Tomato_Late_blight',
        'Tomato_Leaf_Mold',
        'Tomato__Tomato_YellowLeaf__Curl_Virus',
        'Tomato_healthy'
    ]
    
    print("📁 Creating test dataset structure...")
    for class_name in classes:
        class_dir = test_dir / class_name
        class_dir.mkdir(exist_ok=True)
        print(f"✅ Created: {class_dir}")
    
    print(f"\n🎯 Created {len(classes)} class directories")
    print("💡 Now manually add 5 images to each class folder")

if __name__ == "__main__":
    create_test_dataset_structure()