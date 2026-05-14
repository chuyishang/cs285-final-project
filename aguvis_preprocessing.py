import os
import json
import re
from datasets import load_dataset
from PIL import Image
from io import BytesIO
from tqdm import tqdm

# Configuration
AGUVIS_JSON_DIRECTORY = "aguvis"  # Set to whatever directory contains the aguvis json files
OUTPUT_DIRECTORY = "aguvis_converted"  # Directory to save converted files

def convert_to_1000_scale(entry):
    """Convert pyautogui coordinates from 0-1 scale to 0-1000 scale"""
    string_to_scale = entry["conversations"][1]["value"]
    
    # Pattern to match pyautogui functions with coordinate parameters
    # Matches: pyautogui.click(x=0.5, y=0.3) or pyautogui.moveTo(0.5, 0.3) etc.
    patterns = [
        # Named parameters: x=0.5, y=0.3
        (r'([xy])=(0?\.\d+|[01]\.0*)', lambda m: f'{m.group(1)}={float(m.group(2)) * 1000:.1f}'),
        # Positional parameters in common pyautogui functions
        (r'(pyautogui\.\w+\()\s*(0?\.\d+|[01]\.0*)\s*,\s*(0?\.\d+|[01]\.0*)', 
         lambda m: f'{m.group(1)}{float(m.group(2)) * 1000:.1f}, {float(m.group(3)) * 1000:.1f}'),
    ]
    
    converted_string = string_to_scale
    
    # Apply each pattern
    for pattern, replacement in patterns:
        converted_string = re.sub(pattern, replacement, converted_string)
    
    # Update the entry
    entry["conversations"][1]["value"] = converted_string
    return entry

def main():
    num_total = 0
    num_converted = 0
    
    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
    
    for json_filename in os.listdir(AGUVIS_JSON_DIRECTORY):
        if not json_filename.endswith(".json"):
            continue
        
        json_filepath = os.path.join(AGUVIS_JSON_DIRECTORY, json_filename)
        
        with open(json_filepath, "r") as f:
            aguvis_data = json.load(f)
        
        converted_data = []
        for entry in tqdm(aguvis_data, desc=f"Processing {json_filename}"):
            num_total += 1
            converted_entry = convert_to_1000_scale(entry)
            converted_data.append(converted_entry)
            num_converted += 1
        
        # Save converted data
        output_filepath = os.path.join(OUTPUT_DIRECTORY, "converted_" + json_filename)
        with open(output_filepath, "w") as f:
            json.dump(converted_data, f, indent=2)
        
        print(f"Saved converted file to {output_filepath}")
    
    print(f"\nConversion complete!")
    print(f"Total entries processed: {num_total}")
    print(f"Total entries converted: {num_converted}")

if __name__ == "__main__":
    main()