#!/usr/bin/env python
import os
import json
import argparse
import yaml

def str2bool(s):
    return s.lower() == "true"

def main(params):
    src_dir = params["src_dir"]
    project_name = params["project_name"]
    dataset = params["dataset"]
    model_names = params["model_names"]
    folds = params["folds"]
    all_dir = params["all_dir"]
    launch_file = params["launch_file"]
    
    # Ensure the output directory exists
    if not os.path.exists(all_dir):
        os.makedirs(all_dir)
    
    # Load wandb configuration
    WANDB_API_KEY = os.getenv("WANDB_API_KEY")
    if WANDB_API_KEY is None:
        try:
            with open("../configs/wandb.json") as fin:
                wandb_config = json.load(fin)
                WANDB_API_KEY = wandb_config["api_key"]
        except Exception as e:
            print(f"Error loading wandb config: {e}")
            WANDB_API_KEY = "YOUR_API_KEY"
    
    print(f"Using WANDB_API_KEY: {WANDB_API_KEY}")
    
    with open(launch_file, "w") as fallsh:
        pre = f"WANDB_API_KEY={WANDB_API_KEY} wandb sweep "
        
        # Iterate over all datasets
        for dataset_name in dataset.split(","):
            # Iterate over all models
            for model in model_names.split(","):
                # Build the source yaml file path
                fpath = os.path.join(src_dir, f"{model}.yaml")
                
                # Check if the source file exists
                if not os.path.exists(fpath):
                    print(f"Warning: Source file {fpath} does not exist. Skipping.")
                    continue
                
                # Read the source YAML file contents
                with open(fpath, "r") as fin:
                    yaml_content = fin.read()
                
                # Parse YAML into a Python object
                try:
                    yaml_dict = yaml.safe_load(yaml_content)
                except Exception as e:
                    print(f"Error parsing YAML in {fpath}: {e}")
                    continue
                
                # Iterate over all folds
                for fold in folds.split(","):
                    # Create the target yaml filename
                    fname = f"{dataset_name}_{model}_{fold}.yaml"
                    ftarget = os.path.join(all_dir, fname)
                    
                    # Modify the YAML object
                    modified_yaml = yaml_dict.copy()
                    
                    # Check if parameters contain dataset_name or dataset and update accordingly
                    if 'parameters' in modified_yaml:
                        if 'dataset_name' in modified_yaml['parameters']:
                            # If dataset_name exists, update it
                            modified_yaml['parameters']['dataset_name']['values'] = [dataset_name]
                            print(f"Updated dataset_name to {dataset_name}")
                        elif 'dataset' in modified_yaml['parameters']:
                            # If dataset exists, update it
                            modified_yaml['parameters']['dataset']['values'] = [dataset_name]
                            print(f"Updated dataset to {dataset_name}")
                        else:
                            # If neither exists, print a warning
                            print(f"Warning: Neither dataset_name nor dataset found in {fpath}")
                            # Add dataset_name parameter
                            modified_yaml['parameters']['dataset_name'] = {'values': [dataset_name]}
                            print(f"Added dataset_name parameter with value {dataset_name}")
                    
                    # Update fold value
                    if 'parameters' in modified_yaml and 'fold' in modified_yaml['parameters']:
                        modified_yaml['parameters']['fold']['values'] = [int(fold)]
                    
                    # Add sweep name
                    modified_yaml_with_name = {
                        'name': f"{dataset_name}_{model}_{fold}"
                    }
                    modified_yaml_with_name.update(modified_yaml)
                    # Same search budget for every model/fold so comparisons are fair
                    if params.get("run_cap"):
                        modified_yaml_with_name['run_cap'] = int(params["run_cap"])
                    
                    # Write to the target file
                    with open(ftarget, "w") as fout:
                        yaml.dump(modified_yaml_with_name, fout, default_flow_style=False)
                    
                    print(f"Created sweep config: {ftarget}")
                    
                    # Add sweep command to the launch script
                    fallsh.write(f"{pre} {ftarget}")
                    if project_name:
                        fallsh.write(f" --project {project_name}")
                    fallsh.write("\n")
        
        # Add execute permission
        os.chmod(launch_file, 0o755)
        print(f"Generated sweep launch script: {launch_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_dir", type=str, default="./seedwandb/")
    parser.add_argument("--project_name", type=str, default="pycd-experiments")
    parser.add_argument("--dataset", type=str, default="assist2009")
    parser.add_argument("--model_names", type=str, default="neuralcdm")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--all_dir", type=str, default="all_sweeps")
    parser.add_argument("--launch_file", type=str, default="all_start.sh")
    parser.add_argument("--run_cap", type=int, default=None,
                        help="Max runs per sweep; use the same value for all models to equalize search budget")
    
    args = parser.parse_args()
    params = vars(args)
    print(params)
    main(params)