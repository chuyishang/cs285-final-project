#!/usr/bin/env python3
"""
Convert preference tree dataset to simple graph format.
Processes all JSONL files in a directory and outputs single-step negatives.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any
import argparse

from go_browse_paths import (
    DEFAULT_GRAPH_DATASET_PATH,
    DEFAULT_PREFERENCE_TREES_DIR,
)


def load_jsonl(file_path: str) -> List[Dict]:
    """Load JSONL file."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def convert_example_to_graph_format(example: Dict) -> List[Dict]:
    """
    Convert a single preference tree example to graph format.
    Returns one entry per step with positive and negative actions.
    """
    results = []
    
    if 'local_steps' not in example:
        return results
    
    goal = example['goal']
    domain = example.get('domain', 'unknown')
    nodes = example['nodes']
    
    # Get root URL from first state in gold path
    root_url = ""
    if example.get('gold_path') and len(example['gold_path']) > 0:
        first_state_id = example['gold_path'][0]
        if first_state_id in nodes:
            root_url = nodes[first_state_id].get('url', '')
    
    for step in example['local_steps']:
        state_id = step['state_id']
        current_state = nodes.get(state_id, {})
        
        # Positive action
        gold_action = step['gold_action']
        gold_next_state_id = step['gold_next_state']
        gold_next_state = nodes.get(gold_next_state_id, {})
        
        # Create positive entry
        positive_entry = {
            "graph_data": {
                "domain": domain,
                "root_url": root_url,
                "goal": goal
            },
            "node_data": {
                "node_url": current_state.get('url', ''),
                "node_obs": current_state.get('obs_snippet', ''),
                "node_screenshot": current_state.get('screenshot_path', '')
            },
            "step_data": {
                "action": gold_action,
                "obs": {
                    "axtree_txt": gold_next_state.get('obs_snippet', ''),
                    "url": gold_next_state.get('url', '')
                },
                "step_number": step['step_index'],
                "is_positive": True
            }
        }
        results.append(positive_entry)
        
        # Negative actions (single-step only)
        if 'negative_actions' in step:
            for neg in step['negative_actions']:
                neg_next_state_id = neg.get('next_state')
                neg_next_state = nodes.get(neg_next_state_id, {})
                
                negative_entry = {
                    "graph_data": {
                        "domain": domain,
                        "root_url": root_url,
                        "goal": goal
                    },
                    "node_data": {
                        "node_url": current_state.get('url', ''),
                        "node_obs": current_state.get('obs_snippet', ''),
                        "node_screenshot": current_state.get('screenshot_path', '')
                    },
                    "step_data": {
                        "action": neg['action'],
                        "obs": {
                            "axtree_txt": neg_next_state.get('obs_snippet', ''),
                            "url": neg_next_state.get('url', '')
                        },
                        "step_number": step['step_index'],
                        "is_positive": False,
                        "negative_type": neg.get('negative_type', 'unknown'),
                        "negative_reason": neg.get('reason', '')
                    }
                }
                results.append(negative_entry)
    
    return results


def process_all_jsonl_files(input_dir: str, output_file: str):
    """Process all JSONL files in directory and save to single output file."""
    input_path = Path(input_dir)
    
    # Find all JSONL files
    jsonl_files = list(input_path.glob('*.jsonl'))
    
    print(f"Found {len(jsonl_files)} JSONL files in {input_dir}")
    
    all_results = []
    stats = {
        'total_tasks': 0,
        'total_steps': 0,
        'total_positives': 0,
        'total_negatives': 0,
        'domains': {}
    }
    
    for jsonl_file in jsonl_files:
        print(f"\nProcessing {jsonl_file.name}...")
        examples = load_jsonl(str(jsonl_file))
        print(f"  Loaded {len(examples)} examples")
        
        file_entries = 0
        for example in examples:
            graph_entries = convert_example_to_graph_format(example)
            all_results.extend(graph_entries)
            file_entries += len(graph_entries)
            
            stats['total_tasks'] += 1
            domain = example.get('domain', 'unknown')
            stats['domains'][domain] = stats['domains'].get(domain, 0) + 1
            
            for entry in graph_entries:
                if entry['step_data']['is_positive']:
                    stats['total_positives'] += 1
                else:
                    stats['total_negatives'] += 1
        
        print(f"  Generated {file_entries} graph entries")
    
    stats['total_steps'] = stats['total_positives'] + stats['total_negatives']
    
    # Save results
    print(f"\n{'='*60}")
    print(f"Saving {len(all_results)} entries to {output_file}")
    with open(output_file, 'w') as f:
        for entry in all_results:
            f.write(json.dumps(entry) + '\n')
    
    # Print statistics
    print(f"\n{'='*60}")
    print("Dataset Statistics:")
    print(f"{'='*60}")
    print(f"Total tasks: {stats['total_tasks']}")
    print(f"Total entries: {stats['total_steps']}")
    print(f"  Positive examples: {stats['total_positives']}")
    print(f"  Negative examples: {stats['total_negatives']}")
    print(f"\nDomain distribution:")
    for domain, count in sorted(stats['domains'].items()):
        print(f"  {domain}: {count} tasks")
    print(f"{'='*60}\n")
    
    # Save stats
    stats_file = Path(output_file).parent / 'conversion_stats.json'
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Statistics saved to {stats_file}")
    
    return all_results


def upload_to_huggingface(dataset_path: str, hf_username: str, dataset_name: str, private: bool = False):
    """Upload JSONL file directly to HuggingFace Hub."""
    from huggingface_hub import HfApi

    print(f"\n{'='*60}")
    print("Uploading to HuggingFace Hub")
    print(f"{'='*60}")
    
    # Create repository name
    repo_id = f"{hf_username}/{dataset_name}"
    repo_type = "dataset"
    
    print(f"Repository: {repo_id}")
    print(f"File: {dataset_path}")
    print(f"Private: {private}")
    
    # Initialize HF API
    api = HfApi()
    
    # Create repository if it doesn't exist
    try:
        print(f"\nCreating repository {repo_id}...")
        api.create_repo(
            repo_id=repo_id,
            repo_type=repo_type,
            private=private,
            exist_ok=True
        )
        print("✓ Repository ready")
    except Exception as e:
        print(f"Note: {e}")
    
    # Upload the JSONL file directly
    print(f"\nUploading {dataset_path}...")
    try:
        api.upload_file(
            path_or_fileobj=dataset_path,
            path_in_repo="graph_dataset.jsonl",
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message="Upload graph format dataset with single-step negatives (JSONL format)"
        )
        print("✓ File uploaded successfully")
    except Exception as e:
        print(f"Error uploading file: {e}")
        raise
    
    # Also upload the stats file if it exists
    stats_file = Path(dataset_path).parent / 'conversion_stats.json'
    if stats_file.exists():
        print(f"\nUploading statistics file...")
        try:
            api.upload_file(
                path_or_fileobj=str(stats_file),
                path_in_repo="conversion_stats.json",
                repo_id=repo_id,
                repo_type=repo_type,
                commit_message="Upload dataset statistics"
            )
            print("✓ Statistics uploaded")
        except Exception as e:
            print(f"Warning: Could not upload stats: {e}")
    
    # Create a README with proper YAML frontmatter
    readme_content = """---
license: mit
task_categories:
- reinforcement-learning
- question-answering
language:
- en
tags:
- web-navigation
- preference-learning
- reward-modeling
size_categories:
- 10K<n<100K
---

# Web Agent Graph Dataset

This dataset contains web navigation tasks in graph format with single-step negatives for training reward models.

## Dataset Description

- **Format**: JSON Lines (JSONL)
- **Size**: ~18K entries from 2.8K tasks
- **Domains**: GitLab, OpenStreetMap, Reddit, Shopping, Shopping Admin

## Data Format

Each line in `graph_dataset.jsonl` is a JSON object with three main sections:

### graph_data
Task metadata including domain, root_url, and goal description.

### node_data
Current state information with URL, accessibility tree observation, and screenshot path.

### step_data
Action and outcome with:
- `action`: The action taken
- `obs`: Next state observation
- `step_number`: Step index
- `is_positive`: True for gold actions, False for negatives
- `negative_type`: Classification (easy_negative, hard_negative, detour_negative)
- `negative_reason`: Explanation for negative actions

## Usage

```python
import json

# Load dataset
with open('graph_dataset.jsonl', 'r') as f:
    for line in f:
        entry = json.loads(line)
        goal = entry['graph_data']['goal']
        action = entry['step_data']['action']
        is_positive = entry['step_data']['is_positive']
```

## Statistics

See `conversion_stats.json` for detailed statistics.

## License

MIT License
"""
    
    print(f"\nCreating README...")
    try:
        api.upload_file(
            path_or_fileobj=readme_content.encode(),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message="Add README"
        )
        print("✓ README created")
    except Exception as e:
        print(f"Warning: Could not create README: {e}")
    
    print(f"\n✓ Successfully uploaded to https://huggingface.co/datasets/{repo_id}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Convert preference tree JSONL files to simple graph format'
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        default=DEFAULT_PREFERENCE_TREES_DIR,
        help='Input directory containing JSONL files'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        default=DEFAULT_GRAPH_DATASET_PATH,
        help='Output JSONL file path'
    )
    parser.add_argument(
        '--hf_username',
        type=str,
        help='HuggingFace username (required for upload)'
    )
    parser.add_argument(
        '--dataset_name',
        type=str,
        default='web-agent-graph-dataset',
        help='Name for the HuggingFace dataset'
    )
    parser.add_argument(
        '--private',
        action='store_true',
        help='Make the dataset private on HuggingFace'
    )
    parser.add_argument(
        '--skip_upload',
        action='store_true',
        help='Skip uploading to HuggingFace (only process locally)'
    )
    
    args = parser.parse_args()
    
    # Create output directory if needed
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Process all JSONL files
    all_results = process_all_jsonl_files(args.input_dir, args.output_file)
    
    # Upload to HuggingFace if requested
    if not args.skip_upload:
        if not args.hf_username:
            print("\nError: --hf_username is required for upload")
            print("Use --skip_upload to only process locally")
            return
        
        upload_to_huggingface(
            args.output_file,
            args.hf_username,
            args.dataset_name,
            args.private
        )
    else:
        print("\nSkipping HuggingFace upload (--skip_upload flag set)")
    
    print("\n✓ Done!")


if __name__ == '__main__':
    main()

# Made with Bob
