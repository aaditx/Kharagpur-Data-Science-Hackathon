import os
import numpy as np
import torch

def sequential_data_generator(file_path: str, block_size: int = 512):
    """
    Generator that yields sequential chunks of tokens from a file.
    
    Args:
        file_path: Path to the text/data file.
        block_size: Size of each chunk in bytes/tokens.
        
    Yields:
        torch.Tensor: A tensor of size (block_size,) containing token indices.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Memory map the file for efficient reading of large files
    data = np.memmap(file_path, dtype=np.uint8, mode='r')
    n = len(data)
    
    print(f"Total tokens in file: {n}")
    
    for i in range(0, n, block_size):
        chunk = data[i:i + block_size]
        
        # If the last chunk is smaller than block_size, we can pad or return as is.
        # Returning as is for now, but converting to torch tensor.
        # Note: Model might expect fixed size, but for "reading" variable last chunk is fine.
        
        x = torch.from_numpy(chunk.astype(np.int64))
        yield x

if __name__ == "__main__":
    # Example usage
    input_file = os.path.join(os.path.dirname(__file__), "input.txt")
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Input file {input_file} not found. Please run train.py first to download it.")
    else:
        print(f"Reading from {input_file}...")
        reader = sequential_data_generator(input_file, block_size=512)
        
        # Read first 3 chunks as a test
        for start_idx, chunk in enumerate(reader):
            print(f"\nChunk {start_idx + 1} (Size: {chunk.size(0)}):")
            # Decode to see text (handling errors for partial utf-8 bytes)
            text = bytes(chunk.tolist()).decode('utf-8', errors='replace')
            print(f"Content preview: {text[:100]}...")
            
            if start_idx >= 2:
                break
