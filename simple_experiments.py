#!/usr/bin/env python3
"""
Simple script to run your exact experiment sequence
"""

import json
import yaml
import subprocess
import time
import sys
import os
import shutil
import glob
from pathlib import Path

def save_experiment_log(ckpt_dir, experiment_name):
    """Save the test.log-0 file with experiment name."""
    # Look for test.log-0 in the checkpoint directory (outputs are usually there)
    ckpt_path = Path(ckpt_dir)
    
    print(f"Looking for logs in: {ckpt_path}")
    
    # Try multiple patterns to find log files
    log_patterns = [
        str(ckpt_path / "**/test.log-0"),
        str(ckpt_path / "**/*.log"),
        str(ckpt_path / "**/test.log*"),
    ]
    
    all_log_files = []
    for pattern in log_patterns:
        found_files = glob.glob(pattern, recursive=True)
        all_log_files.extend(found_files)
        print(f"Pattern '{pattern}' found {len(found_files)} files")
    
    # Remove duplicates
    log_files = list(set(all_log_files))
    
    if log_files:
        # Take the most recent log file
        latest_log = max(log_files, key=os.path.getctime)
        print(f"Found {len(log_files)} log files, using most recent: {latest_log}")
        
        # Create a new filename with experiment name
        log_dir = Path(latest_log).parent
        new_log_name = f"{experiment_name}_test.log"
        new_log_path = log_dir / new_log_name
        
        # Copy the log file
        shutil.copy2(latest_log, new_log_path)
        print(f"✓ Log saved as: {new_log_path}")
    else:
        print(f"⚠ No log files found in checkpoint directory")
        # List what's actually in the checkpoint directory for debugging
        if ckpt_path.exists():
            print(f"Contents of {ckpt_path}:")
            for item in ckpt_path.rglob("*"):
                if item.is_file():
                    print(f"  {item}")
        else:
            print(f"Checkpoint directory does not exist: {ckpt_path}")

def modify_config(config_path, attack_name, epsilon, mask_ratio=1.0, task_mode='segmentation', attack_kwargs=None):
    """Modify config for specific attack parameters."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set evaluator target based on task mode
    if task_mode == 'classification':
        config['task']['evaluator']['_target_'] = 'pangaea.engine.adv_evaluator.AdvLinearClassificationEvaluator'
    else:  # segmentation
        config['task']['evaluator']['_target_'] = 'pangaea.engine.adv_evaluator.AdvEvaluator'
    
    # Set attack parameters
    config['task']['evaluator']['attack_name'] = attack_name
    config['task']['evaluator']['epsilon'] = epsilon
    config['task']['evaluator']['mask_ratio'] = mask_ratio
    config['task']['evaluator']['theta'] = 1.0
    config['task']['evaluator']['gamma'] = 0.1
    config['task']['evaluator']['attack_kwargs'] = dict(attack_kwargs or {})
    
    # Set finetune to true
    config['finetune'] = True
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    
    print(f"✓ Config modified: {attack_name}, ε={epsilon}, mask_ratio={mask_ratio}")

def run_experiment(ckpt_dir, working_dir, experiment_name):
    """Run the torchrun command."""
    cmd = ["torchrun", "pangaea/run.py", "--config-name=test", f"ckpt_dir={ckpt_dir}"]
    
    print(f"Running: {' '.join(cmd)}")
    print(f"Working directory: {working_dir}")
    print("=" * 60)
    print("EXPERIMENT OUTPUT:")
    print("=" * 60)
    
    original_cwd = os.getcwd()
    os.chdir(working_dir)
    
    try:
        # Run without capturing output so we can see it in real-time
        result = subprocess.run(cmd, check=True)
        print("\n" + "=" * 60)
        print("✓ Experiment completed successfully")
        
        # Save log with experiment name
        save_experiment_log(ckpt_dir, experiment_name)
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Experiment failed with return code: {e.returncode}")
        
        # Try to save log even if experiment failed
        try:
            save_experiment_log(ckpt_dir, f"{experiment_name}_FAILED")
        except:
            pass
            
        return False
    finally:
        os.chdir(original_cwd)

ATTACK_CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "attack"
ATTACK_NAMES = ["fgsm", "ifgsm", "mi-fgsm", "pgd", "apgd"]
# Tag appended to log names (e.g. pgd_eps0p1_mask1p0_v2_test.log), so logs written by different versions of the
# attack code never overwrite each other. Override per run with --tag.
ATTACK_CODE_VERSION = "v2"


def load_attack(name):
    with open(ATTACK_CONFIG_DIR / f"{name}.yaml") as f:
        cfg = yaml.safe_load(f)
    return cfg["name"], cfg["epsilon"], cfg.get("mask_ratio", 1.0), cfg.get("kwargs") or {}


ALL_ATTACKS = {name: load_attack(name) for name in ATTACK_NAMES}

def main():
    attacks_arg = None
    eps_override = None
    kw_override = {}
    log_tag = ATTACK_CODE_VERSION
    positional = []
    for a in sys.argv[1:]:
        if a.startswith("--attacks="):
            attacks_arg = a.split("=", 1)[1]
        elif a.startswith("--eps="):
            eps_override = float(a.split("=", 1)[1])
        elif a.startswith("--kw="):  # JSON merged into every selected attack's kwargs (diagnostics; use with --tag)
            kw_override = json.loads(a.split("=", 1)[1])
        elif a.startswith("--tag="):  # log-name tag instead of ATTACK_CODE_VERSION (e.g. v2alt for ablation re-runs)
            log_tag = a.split("=", 1)[1]
        else:
            positional.append(a)

    if len(positional) < 1 or len(positional) > 2:
        print("Usage: python simple_experiments.py <ckpt_dir> [task_mode] [--attacks=fgsm,ifgsm,...]")
        print("  ckpt_dir: Path to checkpoint directory")
        print("  task_mode: 'classification' or 'segmentation' (default: 'segmentation')")
        print(f"  --attacks: comma-separated subset of {list(ALL_ATTACKS)} (default: all five)")
        print("  --tag: log-name tag (default: v2), e.g. --tag=v2alt so a re-run does not overwrite the _v2 logs")
        print("  --kw: JSON merged into the attack kwargs, e.g. --kw='{\"random_start\": false}' (pair with --tag)")
        print("  --eps: override every selected attack's epsilon (z-score units; PGD/APGD step sizes scale with it)")
        print("  Config will be auto-detected as <ckpt_dir>/configs/config.yaml")
        sys.exit(1)

    ckpt_dir = positional[0]
    task_mode = positional[1] if len(positional) > 1 else 'segmentation'
    
    if task_mode not in ['classification', 'segmentation']:
        print("Error: task_mode must be 'classification' or 'segmentation'")
        sys.exit(1)
    
    # Auto-detect config path
    config_path = Path(ckpt_dir) / 'configs' / 'config.yaml'
    
    # The working directory should be the pangaea4sec repo root (this script's directory)
    working_dir = Path(__file__).resolve().parent
    
    # Verify paths exist
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    
    if not Path(ckpt_dir).exists():
        print(f"Error: Checkpoint directory not found: {ckpt_dir}")
        sys.exit(1)
        
    if not working_dir.exists():
        print(f"Error: Working directory not found: {working_dir}")
        sys.exit(1)
    
    # Backup original config
    backup_path = config_path.with_suffix('.yaml.backup')
    subprocess.run(['cp', str(config_path), str(backup_path)])
    print(f"✓ Config backed up to: {backup_path}")
    
    if attacks_arg:
        names = [n.strip() for n in attacks_arg.split(",")]
        unknown = [n for n in names if n not in ALL_ATTACKS]
        if unknown:
            print(f"Error: unknown attack(s) {unknown}, choices are {list(ALL_ATTACKS)}")
            sys.exit(1)
        experiments = [ALL_ATTACKS[n] for n in names]
    else:
        experiments = list(ALL_ATTACKS.values())
    if eps_override is not None:
        experiments = [(n, eps_override, m, kw) for n, _, m, kw in experiments]
    if kw_override:
        experiments = [(n, e, m, {**kw, **kw_override}) for n, e, m, kw in experiments]
    
    try:
        for i, (attack_name, epsilon, mask_ratio, attack_kwargs) in enumerate(experiments, 1):
            print(f"\n{'='*60}")
            print(f"EXPERIMENT {i}/{len(experiments)}: {attack_name.upper()}")
            print(f"{'='*60}")
            
            # Modify config
            modify_config(config_path, attack_name, epsilon, mask_ratio, task_mode, attack_kwargs)
            
            # Create experiment name for log saving
            exp_name = f"{attack_name}_eps{epsilon}_mask{mask_ratio}_{log_tag}".replace(".", "p").replace("-", "")
            
            # Run experiment
            success = run_experiment(ckpt_dir, working_dir, exp_name)
            
            if not success:
                print(f"Experiment {attack_name} failed, but continuing...")
            
            # Wait between experiments (except last one)
            if i < len(experiments):
                print("Waiting 30 seconds before next experiment...")
                time.sleep(30)
    
    finally:
        # Restore original config
        subprocess.run(['cp', str(backup_path), str(config_path)])
        print("✓ Original config restored")

def _exit_on_sigterm(signum, frame):
    # SIGTERM (kill, timeout, job schedulers) would otherwise end the process without running main()'s
    # `finally`, leaving the checkpoint's configs/config.yaml in the attack state for every later evaluation.
    sys.exit(128 + signum)


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    main()