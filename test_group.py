import torch

try:
    # Try loading on CPU first
    x = torch.load("/home/duanlei/AccPriSTI/sample_pems08_ddpm_pristi/0/sample_1962.pt", map_location="cpu")
    print("File loaded successfully!")
    print(f"Content type: {type(x)}")
    
    # If it's a tensor, print its shape
    if isinstance(x, torch.Tensor):
        print(f"Tensor shape: {x.shape}")
    # If it's a dict, print its keys
    elif isinstance(x, dict):
        print(f"Dictionary keys: {x.keys()}")
    
    # Re-save the file (creates a fresh copy)
    torch.save(x, "/home/duanlei/AccPriSTI/sample_pems08_ddpm_pristi/0/sample_1962_fixed.pt")
    print("File re-saved successfully as sample_1962_fixed.pt")

except Exception as e:
    print(f"Failed to load file: {str(e)}")