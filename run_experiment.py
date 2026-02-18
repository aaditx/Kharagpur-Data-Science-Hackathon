import torch
import numpy as np
import os
from bdh.bdh import BDH, BDHConfig # ADJUST THIS IMPORT based on your repo structure!

# Configuration
BLOCK_SIZE = 512
DEVICE = 'cpu' # Keep cpu for Windows stability
DTYPE = np.uint16 

def get_data_loader(file_path):
    # Reads the .bin file efficiently
    data = np.memmap(file_path, dtype=DTYPE, mode='r')
    total_tokens = len(data)
    for i in range(0, total_tokens, BLOCK_SIZE):
        chunk = data[i:i+BLOCK_SIZE]
        # Pad last chunk if needed
        if len(chunk) < BLOCK_SIZE:
             padding = np.zeros(BLOCK_SIZE - len(chunk), dtype=DTYPE)
             chunk = np.concatenate((chunk, padding))
        yield torch.from_numpy(chunk.astype(np.int64))

def run_sequence(model, data_loader, initial_state=None):
    model.eval()
    total_loss = 0
    steps = 0
    state = initial_state
    
    with torch.no_grad():
        for chunk in data_loader:
            if len(chunk) < 2:
                continue
                
            inputs = chunk[:-1].unsqueeze(0).to(DEVICE)
            targets = chunk[1:].unsqueeze(0).to(DEVICE)
            
            # RUN MODEL
            output = model(inputs, targets=targets, state=state)
            
            # Unpack strictly based on length to be safe
            if len(output) == 3:
                _, loss, state = output
            else:
                loss, state = output
                
            if loss is not None:
                total_loss += loss.item()
                steps += 1
            
            if steps % 10 == 0:
                print(f"  > Step {steps}: Loss {loss.item() if loss else 0:.4f}")
                
            # STOP EARLY for testing (remove this later to read whole book)
            if steps >= 50: 
                break
                
    return total_loss / steps, state

# --- MAIN EXECUTION ---
print("Initializing Baby Dragon...")
config = BDHConfig(n_embd=128, n_layer=4, vocab_size=50304)
model = BDH(config) # Small model for CPU testing
model.to(DEVICE)

# Paths (Update these names to match your files!)
novel_path = "data/processed/The Count of Monte Cristo.bin"
backstory_path = "data/processed/backstory_fake.txt.bin"

# Get loaders
novel_loader_baseline = get_data_loader(novel_path) # Fresh iterator for baseline
backstory_loader = get_data_loader(backstory_path)
novel_loader_experiment = get_data_loader(novel_path) # Fresh iterator for experiment

# --- RUN 1: BASELINE (No Backstory) ---
print("\n=== RUN 1: BASELINE (No Backstory) ===")
print("Reading Novel with state=None...")
baseline_loss, _ = run_sequence(model, novel_loader_baseline, initial_state=None)
print(f"Baseline Loss: {baseline_loss:.4f}")

# --- RUN 2: EXPERIMENT (With Backstory) ---
print("\n=== RUN 2: EXPERIMENT (With Backstory) ===")
print("Phase 1: Priming with Backstory...")
# Initialize with None again just to be sure we are starting fresh
_, primed_state = run_sequence(model, backstory_loader, initial_state=None)
print("State Primed!")

print("Phase 2: Reading Novel with False Memories...")
experiment_loss, final_state = run_sequence(model, novel_loader_experiment, initial_state=primed_state)
print(f"Experiment Loss: {experiment_loss:.4f}")

# --- COMPARISON RESULTS ---
print("\n=== RESULTS ===")
delta = experiment_loss - baseline_loss
print(f"Delta (Experiment - Baseline) = {delta:.4f}")

if delta > 0:
    print('Prediction: CONTRADICT (Backstory made it worse)')
elif delta < 0:
    print('Prediction: CONSISTENT (Backstory helped)')
else:
    print('Prediction: NEUTRAL (No change)')
