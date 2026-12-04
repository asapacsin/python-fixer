"""Prepare immutable local WASI rewards and measure the selected SFT baseline.

No optimizer or training update is created. Model generation is greedy inference.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from python_fixer.common import canonical_bytes, digest
from python_fixer.data.models import load_problems
from python_fixer.sandbox.gateway import verify_problem
from scripts.grpo_wasi_scoring import make_sandbox, isolation_preflight, score_validation_candidates
from scripts.train_grpo import load_config, sha256, resolve


def prepare():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-dir', type=Path, help='local runtime override for CPU preparation')
    parser.add_argument('--data-only', action='store_true', help='verify train data without loading a model')
    parser.add_argument('--model-dir', type=Path, help='local copy of the pinned merged model (hash still enforced)')
    parser.add_argument('--device', default='cuda', help='inference device for the greedy parent baseline (cuda or cpu)')
    args = parser.parse_args()
    cfg = load_config()
    if args.runtime_dir:
        cfg['sandbox']['runtime_dir'] = str(args.runtime_dir.absolute())
    if args.model_dir:
        cfg['model_dir'] = str(args.model_dir.absolute())
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1')
    output = (ROOT / cfg['train_jsonl']).parent
    output.mkdir(parents=True, exist_ok=True)
    sandbox = make_sandbox(cfg)
    isolation = isolation_preflight(sandbox)
    (output / 'isolation.json').write_text(json.dumps(isolation, indent=2) + '\n')
    source = ROOT / 'verification/evidence/m1-v9/m1-fixtures-v9/train.jsonl'
    if sha256(source) != cfg['source_train_sha256']:
        raise ValueError('frozen train source hash mismatch')
    identity = {'source_sha256': cfg['source_train_sha256'], 'policy_sha256': sandbox.policy.sha256,
                'runtime_identity': sandbox.policy.image, 'verification_repeats': 3}
    cache = output / 'registry-manifest.json'
    if cache.exists():
        manifest = json.loads(cache.read_text())
        if any(manifest.get(k) != v for k,v in identity.items()) or sha256(output/'train.jsonl') != manifest['train_sha256']:
            raise ValueError('prepared registry identity changed; use a new immutable preparation directory')
        print('Reusing verified train registry', flush=True)
    else:
        rows = load_problems(source)
        def verify(row):
            row = dict(row)
            row['verification'] = {'status':'NOT_RUN'}
            return verify_problem(sandbox, row, repeats=3)
        verified = []
        evidence = output / 'evidence'
        evidence.mkdir(exist_ok=True)
        with ThreadPoolExecutor(cfg['sandbox']['reward_workers']) as pool:
            for n,(row,proof) in enumerate(pool.map(verify, rows),1):
                verified.append(row)
                (evidence/(row['problem_id']+'.json')).write_bytes(canonical_bytes(proof)+b'\n')
                if n % 25 == 0: print(f'Verified {n}/{len(rows)} training rows', flush=True)
        (output/'train.jsonl').write_bytes(b''.join(canonical_bytes(row)+b'\n' for row in verified))
        manifest = {**identity, 'rows':len(verified), 'train_sha256':sha256(output/'train.jsonl'),
                    'evidence_sha256':{row['problem_id']:row['verification']['evidence_sha256'] for row in verified}}
        cache.write_bytes(canonical_bytes(manifest)+b'\n')
    if args.data_only:
        print(json.dumps(manifest, indent=2), flush=True)
        return
    model_dir = resolve(cfg['model_dir'])
    if sha256(model_dir/'model.safetensors') != cfg['model_sha256']:
        raise ValueError('selected seed-17 SFT model hash mismatch')
    parent_path = output / 'parent.json'
    # Reuse only hash-bound greedy generations; scoring is repeated for a new policy.
    previous = ROOT / '.ai-native/wasi'
    if not parent_path.exists() and previous != output and (previous/'parent.json').exists():
        prior = json.loads((previous/'parent.json').read_text())
        if (prior.get('model_sha256') == cfg['model_sha256']
                and prior.get('prompt_export_sha256') == sha256(resolve(cfg['prompt_export']))
                and prior.get('candidate_file_sha256') == sha256(previous/'parent.candidates.jsonl')):
            shutil.copyfile(previous/'parent.json', parent_path)
            shutil.copyfile(previous/'parent.candidates.jsonl', output/'parent.candidates.jsonl')
    if parent_path.exists():
        parent = json.loads(parent_path.read_text())
        if (parent['model_sha256'] != cfg['model_sha256']
                or parent['prompt_export_sha256'] != sha256(resolve(cfg['prompt_export']))
                or parent['tokenizer_sha256'] != sha256(model_dir/'tokenizer.json')):
            raise ValueError('prepared parent model/prompt identity changed')
        if parent['policy_sha256'] != make_sandbox(cfg,validation=True).policy.sha256:
            cpath = output/'parent.candidates.jsonl'
            if sha256(cpath) != parent['candidate_file_sha256']:
                raise ValueError('cached parent candidate hash mismatch')
            print('Rescoring hash-verified parent candidates under the updated WASI policy',flush=True)
            report = score_validation_candidates(resolve(cfg['validation_jsonl']),cpath,cfg,
                        seed=17,step=25,run_id='seed17-sft-wasi-baseline')
            parent = {**report, **{k:parent[k] for k in ('model_sha256','tokenizer_sha256','prompt_export_sha256')}}
            parent_path.write_text(json.dumps(parent,indent=2)+'\n')
    else:
        from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
        import torch
        from scripts.export_sft_validation_prompts import parse_prompt_export
        from python_fixer.training.grpo_run import greedy_candidates
        set_seed(17)
        tokenizer = AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_dir,torch_dtype=torch.bfloat16,
                    attn_implementation='sdpa',local_files_only=True).to(args.device)
        print('Measuring seed-17 SFT baseline on 32 validation problems (inference only)',flush=True)
        prompts = parse_prompt_export(resolve(cfg['prompt_export']).read_bytes())
        candidates = greedy_candidates(model,tokenizer,prompts,512)
        cpath = output/'parent.candidates.jsonl'
        cpath.write_text(''.join(json.dumps(c,separators=(',',':'))+'\n' for c in candidates))
        parent = score_validation_candidates(resolve(cfg['validation_jsonl']),cpath,cfg,
                    seed=17,step=25,run_id='seed17-sft-wasi-baseline')
        parent.update(inference_device=args.device, inference_dtype='bfloat16',
                      model_sha256=cfg['model_sha256'],tokenizer_sha256=sha256(model_dir/'tokenizer.json'),
                      prompt_export_sha256=sha256(resolve(cfg['prompt_export'])))
        parent_path.write_text(json.dumps(parent,indent=2)+'\n')
    result = {'train_sha256':manifest['train_sha256'], 'train_rows':manifest['rows'],
              'parent_solved':parent['solved'], 'parent_evaluation_run_id':parent['evaluation_run_id'],
              'train_policy_sha256':sandbox.policy.sha256, 'validation_policy_sha256':parent['policy_sha256'],
              'runtime_identity':sandbox.policy.image, 'training_updates':0}
    (output/'preparation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    prepare()
