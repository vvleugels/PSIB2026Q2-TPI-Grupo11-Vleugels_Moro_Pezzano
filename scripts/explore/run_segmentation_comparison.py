#!/usr/bin/env python3
"""Run the frozen three-recipe, five-fold experiment with bounded CPU concurrency."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from run_patient_fold import atomic_json,source_identity
from psib.learning.data import file_hash


def run_recipe(recipe,args,protocol):
    root=Path(args.root);runner=Path(__file__).with_name('run_patient_fold.py')
    evaluator=Path(__file__).with_name('evaluate_patient_fold.py')
    folds=root/'patient_folds.json'
    for fold in range(5):
        output=root/recipe/f'fold_{fold}'
        command=[sys.executable,str(runner),'--folds',str(folds),'--fold',str(fold),
            '--recipe',recipe,'--data-dir',args.data_dir,'--cache-root',args.cache_root,'--output',str(output),
            '--epochs','60','--steps','100','--batch','2' if recipe=='3d' else '8','--threads','2']
        complete=output/'completed.json'
        if complete.exists():
            config=json.loads((output/'run.json').read_text());done=json.loads(complete.read_text())
            if done['benchmark'] or done['epochs']!=60 or config['folds_sha256']!=file_hash(folds) or config['recipe']!=recipe or config['fold']!=fold:
                raise ValueError('Existing completed run does not match protocol')
            expected=dict(epochs=60,steps=100,batch=2 if recipe=='3d' else 8,width=12,patch2d=128,
                patch3d=[16,96,96],lr=.0005,validate_every=10,seed=2026,device='cpu')
            if any(config[k]!=v for k,v in expected.items()) or config['code_sha256']!=source_identity()[1]:
                raise ValueError('Existing run configuration or source differs')
            if not (output/'best.pt').exists():raise ValueError('Completed run lacks selected checkpoint')
        else:
            if output.exists():
                # Resume preserves the original thread count and all other configuration.
                config=json.loads((output/'run.json').read_text())
                command[-1]=str(config['threads']);command.append('--resume')
            with (root/f'{recipe}_fold{fold}.log').open('a') as log:
                print(f'Training {recipe} fold {fold}',flush=True)
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        evaluation=root/'evaluation'/recipe/f'fold_{fold}'
        command=[sys.executable,str(evaluator),'--checkpoint',str(output/'best.pt'),
            '--folds',str(folds),'--data-dir',args.data_dir,'--cache-root',args.cache_root,
            '--output',str(evaluation),'--threads','2']
        if evaluation.exists():command.append('--resume')
        with (root/f'{recipe}_evaluation_fold{fold}.log').open('a') as log:
            print(f'Evaluating {recipe} fold {fold}',flush=True)
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(f'Completed {recipe} fold {fold}',flush=True)
    return recipe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--data-dir',default='data/fullDB')
    p.add_argument('--cache-root',required=True);args=p.parse_args();root=Path(args.root)
    with (root/'comparison.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=json.loads((root/'protocol.json').read_text())
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(run_recipe,recipe,args,protocol) for recipe in ('baseline','corrected','3d')]
            for future in futures:future.result()
        report=root/'comparison_report'
        subprocess.run([sys.executable,str(Path(__file__).with_name('report_patient_folds.py')),
            '--folds',str(root/'patient_folds.json'),'--baseline',str(root/'evaluation/baseline'),
            '--corrected',str(root/'evaluation/corrected'),'--volumetric',str(root/'evaluation/3d'),
            '--output',str(report)],check=True)
        atomic_json(root/'comparison_completed.json',dict(recipes=['baseline','corrected','3d'],folds=5,
            protocol_sha256=file_hash(root/'protocol.json'),report=str(report)))


if __name__=='__main__':main()
