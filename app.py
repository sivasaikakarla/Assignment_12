import gradio as gr
import torch
import torch.nn.functional as F
import tiktoken
from model import GPT, GPTConfig # Import your classes from model.py
from huggingface_hub import hf_hub_download # To download model from LFS
import os

# --- Configuration ---
MODEL_REPO = None # Set this to "your-hf-username/your-space-name" if you upload weights to a separate repo
MODEL_FILENAME = "gpt_model_shakespeare.pth" # Your saved weights
DEVICE = "cpu" # HF Spaces free tier runs on CPU

# --- Helper function to load model ---
def load_model():
    # Check if the model file is already in the local directory
    if not os.path.exists(MODEL_FILENAME):
        print(f"{MODEL_FILENAME} not found locally. Attempting to download from HF Hub...")
        # If MODEL_REPO is set, download from there.
        # If not, it assumes the file is part of *this* Space's repo.
        # We need to determine the current space's repo ID.
        try:
            repo_id = os.environ.get("SPACE_ID") # Get Space ID from env
            if repo_id:
                hf_hub_download(
                    repo_id=repo_id,
                    filename=MODEL_FILENAME,
                    local_dir=".",
                    repo_type="space"
                )
            else:
                raise ValueError("SPACE_ID environment variable not set. Cannot determine repo ID.")
        except Exception as e:
            print(f"Could not download {MODEL_FILENAME}: {e}")
            print("Please make sure you have uploaded gpt_model_shakespeare.pth to this Space's repo.")
            return None, None
    
    print("Loading tokenizer...")
    enc = tiktoken.get_encoding('gpt2')
    print("Tokenizer loaded.")
    
    print("Loading model...")
    config = GPTConfig()
    model = GPT(config)
    model.to(DEVICE)
    
    try:
        # Load the state dict
        state_dict = torch.load(MODEL_FILENAME, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.eval() # Set model to evaluation mode
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return None, None
        
    return model, enc

# --- Load Model and Tokenizer (globally) ---
model, enc = load_model()

# --- Generation Function ---
def generate_text(prompt, max_length=100, num_return_sequences=1):
    if model is None or enc is None:
        return "Error: Model is not loaded. Please check the server logs."

    # Encode the prompt
    try:
        prompt_tokens = enc.encode(prompt, allowed_special={'<|endoftext|>'})
    except ValueError as e:
        return f"Error encoding prompt: {e}. If you are using special tokens, make sure they are allowed."

    x = (torch.tensor(prompt_tokens, dtype=torch.long, device=DEVICE).unsqueeze(0).repeat(num_return_sequences, 1))

    # Generate
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    
    while x.size(1) < max_length:
        with torch.no_grad():
            logits, _ = model(x) # We don't need loss
            logits = logits[:, -1, :] # Get only the last token's logits
            probs = F.softmax(logits, dim=-1)
            
            # Top-k sampling
            topk_probs, top_indices = torch.topk(probs, 50, dim=-1)
            ix = torch.multinomial(topk_probs, 1) # (B, 1)
            
            # Gather the corresponding indices
            xcol = torch.gather(top_indices, -1, ix) # (B, 1)
            
            # Append to the sequence
            x = torch.cat((x, xcol), dim=1)

    # Decode
    generated_texts = []
    for i in range(num_return_sequences):
        tokens = x[i, :max_length].tolist()
        decoded = enc.decode(tokens)
        generated_texts.append(decoded)
    
    return "\n---\n".join(generated_texts)

# --- Gradio Interface ---
iface = gr.Interface(
    fn=generate_text,
    inputs=[
        gr.Textbox(lines=2, label="Your Prompt", placeholder="Enter your prompt here... e.g., 'ROMEO:'"),
        gr.Slider(10, 250, value=100, label="Max Length"), # Increased max_length
        gr.Slider(1, 4, value=1, step=1, label="Number of Sequences")
    ],
    outputs=gr.Textbox(label="Generated Text", lines=10),
    title="GPT-2 (124M) Trained on Shakespeare",
    description="This is a from-scratch GPT-2 model trained on the complete works of Shakespeare. " \
                "It was trained for 5000 steps to achieve a loss of 0.066. " \
                "Enter a prompt to see what it generates!",
    examples=[
        ["ROMEO:"],
        ["JULIET:"],
        ["To be, or not to be"]
    ]
)

if __name__ == "__main__":
    iface.launch()