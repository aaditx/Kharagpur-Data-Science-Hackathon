import pandas as pd
import torch
import numpy as np
import os
import tiktoken
from bdh.bdh import BDH, BDHConfig  # Adjust import based on your structure!

# --- CONFIGURATION ---
DATA_DIR = "data/processed"
RESULTS_FILE = "results.csv"
DEVICE = 'cpu'
BLOCK_SIZE = 512

# Map CSV Book Names to your .bin filenames
BOOK_MAPPING = {
    'The Count of Monte Cristo': 'The Count of Monte Cristo.bin',
    'In Search of the Castaways': 'In search of the castaways.bin' 
}

# --- HELPER FUNCTIONS ---
def get_data_loader(file_path):
    # Reads the .bin file efficiently
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file: {file_path}")
    data = np.memmap(file_path, dtype=np.uint16, mode='r')
    total_tokens = len(data)
    # Just read the first 20 chunks for speed in this demo (Remove limit for full accuracy!)
    limit = 20 * BLOCK_SIZE 
    for i in range(0, min(total_tokens, limit), BLOCK_SIZE):
        chunk = data[i:i+BLOCK_SIZE]
        if len(chunk) < BLOCK_SIZE: continue # Skip partials
        yield torch.from_numpy(chunk.astype(np.int64))

def run_model(model, loader, initial_state=None):
    model.eval()
    total_loss = 0
    steps = 0
    state = initial_state
    
    with torch.no_grad():
        for chunk in loader:
            if len(chunk) < 2: continue # Need at least 2 tokens for input/target

            inputs = chunk[:-1].unsqueeze(0).to(DEVICE)
            targets = chunk[1:].unsqueeze(0).to(DEVICE)

            # Forward pass
            output = model(inputs, targets=targets, state=state)
            
            # Handle return values
            if len(output) == 3:
                _, loss, state = output
            elif len(output) == 2:
                loss, state = output
            
            if loss is not None:
                total_loss += loss.item()
                steps += 1
            
    return total_loss / steps if steps > 0 else 0, state

# --- MAIN ENGINE ---
def main():
    print("Loading Model...")
    # Initialize your model (Adjust dim/depth to match what you trained/downloaded)
    cfg = BDHConfig(n_embd=128, n_layer=4, vocab_size=50257) 
    model = BDH(cfg)
    model.to(DEVICE)
    
    # Tokenizer for the backstories
    enc = tiktoken.get_encoding("gpt2")

    print("Reading Test CSV...")
    df = pd.read_csv("data/test.csv") # Make sure test.csv is in data/
    results = []

    print(f"Processing {len(df)} examples...")
    
    for index, row in df.iterrows():
        book_name = row['book_name']
        backstory_text = row['content']
        row_id = row['id']
        
        # 1. Get Novel File
        if book_name not in BOOK_MAPPING:
            print(f"Skipping unknown book: {book_name}")
            continue
        
        novel_bin = os.path.join(DATA_DIR, BOOK_MAPPING[book_name])
        
        # 2. Tokenize Backstory
        backstory_tokens = enc.encode_ordinary(backstory_text)
        backstory_tensor = torch.tensor(backstory_tokens, dtype=torch.long).unsqueeze(0).to(DEVICE)
        
        # 3. RUN A/B TEST
        print(f"[{index+1}/{len(df)}] ID {row_id}: Testing...")
        
        # Run A: Baseline (Novel Only)
        loader_base = get_data_loader(novel_bin)
        loss_base, _ = run_model(model, loader_base, initial_state=None)
        
        # Run B: Experiment (Backstory -> State -> Novel)
        # Prime the state
        _, _, primed_state = model(backstory_tensor, state=None) # Get state from backstory
        
        loader_exp = get_data_loader(novel_bin)
        loss_exp, _ = run_model(model, loader_exp, initial_state=primed_state)
        
        # 4. Decide
        delta = loss_exp - loss_base
        prediction = 1 if delta < 0 else 0
        
        print(f"   Delta: {delta:.5f} -> Pred: {prediction}")
        results.append({'id': row_id, 'prediction': prediction})

    # Save
    res_df = pd.DataFrame(results)
    res_df.to_csv(RESULTS_FILE, index=False)
    print(f"Done! Results saved to {RESULTS_FILE}")

if __name__ == "__main__":
    main()