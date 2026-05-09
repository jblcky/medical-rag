import chromadb
from chromadb.utils import embedding_functions
import ollama
from PIL import Image
import os

def prepare_image_for_moondream(image_path, target_size=(512, 512)):
    """Resizes image to prevent memory overflow on CPU."""
    temp_path = "temp_resized.jpg"
    with Image.open(image_path) as img:
        # Convert to RGB to ensure JPEG compatibility
        if img.mode != "RGB":
            img = img.convert("RGB")
        
        # Use thumbnail to maintain aspect ratio
        img.thumbnail(target_size, Image.Resampling.LANCZOS)
        img.save(temp_path, "JPEG", quality=85)
    
    return temp_path

def multimodal_diagnosis(image_path, symptom_description):
    # 1. Resize and Verbalize (The "Vision Skill")
    resized_img = prepare_image_for_moondream(image_path)
    
    # 1. Image Verbalization (The Vision "Skill")
    print("[*] Analyzing image with Moondream...")
    with open(resized_img, 'rb') as f:
        image_bytes = f.read()
    
    # Moondream converts the visual to clinical text
    vision_res = ollama.generate(
        model='moondream',
        prompt="Describe the skin condition in this photo using clinical terminology for a dermatology guidelines search.",
        images=[image_bytes]
    )
    visual_symptoms = vision_res['response']
    print(f"    [Visual Analysis]: {visual_symptoms}")

    # 2. Retrieval (Search ChromaDB using BOTH text and image description)
    db_client = chromadb.PersistentClient(path="./medical_db")
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    collection = db_client.get_collection(name="acne_guidelines", embedding_function=emb_fn)

    # Search query combines what the patient said and what the model saw
    search_query = f"{symptom_description} {visual_symptoms}"
    results = collection.query(query_texts=[search_query], n_results=3)
    context = "\n\n".join(results['documents'][0])

    # 3. Final Diagnosis (Phi-4 Reasoning)
    system_prompt = (
        "You are a dermatology diagnostic assistant. Use the retrieved medical guidelines "
        "to analyze the patient's symptoms and the visual description of their condition. "
        "Provide a likely diagnosis and treatment options. ALWAYS include a disclaimer."
    )
    
    user_prompt = (
        f"PATIENT SYMPTOMS: {symptom_description}\n"
        f"VISUAL DESCRIPTION: {visual_symptoms}\n\n"
        f"RETRIEVED GUIDELINES:\n{context}"
    )

    print("[*] Generating diagnosis with Phi-4...")
    response = ollama.generate(
        model='phi4:14b-q4_K_M',
        system=system_prompt,
        prompt=user_prompt
    )
    if os.path.exists(resized_img):
        os.remove(resized_img)

    return response['response']

if __name__ == "__main__":
    # Test with a sample image and text
    img = "acne.jpg" 
    symptoms = "red bumpy pustule on my skin for 1 week, all over my face."
    
    report = multimodal_diagnosis(img, symptoms)
    print(f"\n--- MEDICAL REPORT ---\n{report}")
