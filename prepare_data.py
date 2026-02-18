import os
import glob
import numpy as np
import tiktoken

def prepare():
    # Setup paths
    raw_dir = os.path.join('data', 'raw')
    out_dir = os.path.join('data', 'processed')
    os.makedirs(out_dir, exist_ok=True)

    # Use GPT-2 tokenizer (standard for these models)
    enc = tiktoken.get_encoding("gpt2")
    
    # Process all .txt files
    files = glob.glob(os.path.join(raw_dir, "*.txt"))
    
    for file_path in files:
        filename = os.path.basename(file_path)
        name_only = os.path.splitext(filename)[0]
        bin_path = os.path.join(out_dir, f"{name_only}.bin")
        
        print(f"Processing {filename}...")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
            
        # Encode to integers
        tokens = enc.encode_ordinary(text)
        
        # Save as uint16 (efficient memory)
        tokens_np = np.array(tokens, dtype=np.uint16)
        with open(bin_path, 'wb') as f:
            f.write(tokens_np.tobytes())
            
        print(f"Saved {bin_path} ({len(tokens_np)} tokens)")

if __name__ == "__main__":
    prepare()