#!/usr/bin/env python3

import os
import glob

def find_mplug_file():
    """Find mPLUG-Owl3 modeling file in HuggingFace cache"""
    possible_paths = [
        os.path.expanduser("~/.cache/huggingface/modules/transformers_modules"),
        os.path.expanduser("~/.cache/huggingface/hub"),
        "/root/.cache/huggingface/modules/transformers_modules",
        "/root/.cache/huggingface/hub",
    ]
    
    for base_path in possible_paths:
        if os.path.exists(base_path):
            pattern = os.path.join(base_path, "**/modeling_mplugowl3.py")
            files = glob.glob(pattern, recursive=True)
            if files:
                return files[0]
    
    return None

mplug_file = find_mplug_file()

if not mplug_file:
    print("mPLUG-Owl3 modeling file not found!")
    print("Make sure you have run the model at least once to download it.")
    exit(1)

print(f"Found: {mplug_file}")

# Read current file and apply fix
with open(mplug_file, 'r') as f:
    content = f.read()

# Apply the exact fix from the README
fixed_content = content.replace(
    'output = output[:,input_ids.shape[1]:]\n        if decode_text:\n            return self._decode_text(output, tokenizer)\n        return output',
    'if decode_text:\n            output = output[:,input_ids.shape[1]:]\n            return self._decode_text(output, tokenizer)\n        return output'
)

# Write the fixed content
with open(mplug_file, 'w') as f:
    f.write(fixed_content)

print("fixed!")