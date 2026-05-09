import ollama
import os
from PIL import Image

# 1. SETUP PATHS
# Using 'r' before the string handles the Windows backslashes correctly
original_image = r'C:\Users\Jason\Desktop\medical-rag\acne.jpg'
resized_image = 'temp_resized.jpg'

def run_test():
    try:
        # 2. PRE-PROCESS (RESIZE) - Crucial for no-GPU laptops
        print(f"Opening original image: {os.path.basename(original_image)}...")
        with Image.open(original_image) as img:
            # Resize to max 768px while keeping aspect ratio
            img.thumbnail((768, 768))
            img.save(resized_image)
            print(f"Image resized for CPU processing (saved as {resized_image})")

        # 3. VISION ANALYSIS
        print("Sending to Moondream (this may take 10-30 seconds on CPU)...")
        response = ollama.chat(
            model='moondream',
            messages=[{
                'role': 'user',
                'content': 'Describe the visual features of this skin rash (color, shape, borders).',
                'images': [resized_image]
            }]
        )

        print("\n" + "="*30)
        print("MOONDREAM ANALYSIS RESULT:")
        print(response['message']['content'])
        print("="*30)

    except Exception as e:
        print(f"\nError: {e}")
    
    finally:
        # Clean up the temporary small image
        if os.path.exists(resized_image):
            os.remove(resized_image)

if __name__ == "__main__":
    run_test()
