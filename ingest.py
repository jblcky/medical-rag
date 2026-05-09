import fitz  # PyMuPDF
import ollama
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

def process_document(pdf_path):
    if not os.path.exists(pdf_path):
        print(f"Error: File {pdf_path} not found.")
        return

    print(f"[*] Starting ingestion for: {pdf_path}")
    doc = fitz.open(pdf_path)
    final_chunks = []

    # Text Splitter Configuration
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
    )

    for page_num in range(len(doc)):
        page = doc[page_num]
        
        # 1. Extract Text
        page_text = page.get_text()
        
        # 2. Extract Images & Verbalize with Moondream
        image_list = page.get_images(full=True)
        image_descriptions = ""
        
        if image_list:
            print(f"    [!] Found {len(image_list)} image(s) on page {page_num + 1}. Analyzing...")
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]

                # Call Moondream via Ollama
                response = ollama.generate(
                    model='moondream',
                    prompt='Describe the medical details, symptoms, or visible conditions in this image.',
                    images=[image_bytes]
                )
                image_descriptions += f"\n[Image Analysis]: {response['response']}\n"

        # Combine text and image descriptions for this page
        combined_page_content = f"Source: {pdf_path} - Page: {page_num + 1}\n{page_text}\n{image_descriptions}"
        
        # Create Chunks
        page_chunks = text_splitter.split_text(combined_page_content)
        final_chunks.extend(page_chunks)

    print(f"[+] Extraction complete. Created {len(final_chunks)} medical context chunks.")
    return final_chunks

if __name__ == "__main__":
    # Replace with your actual filename
    my_chunks = process_document("./data/acne_guidelines.pdf")
    # Preview first chunk
    if my_chunks:
        print("\n--- SAMPLE CHUNK ---")
        print(my_chunks[0])
