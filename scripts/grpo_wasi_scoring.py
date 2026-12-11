"""Train-only WASI rewards and validation with host-owned expected results."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import uuid

from python_fixer.common import digest
from python_fixer.data.models import load_problems
from python_fixer.evaluation.extraction import extract_module
from python_fixer.sandbox.gateway import execute_suite, Gateway
from python_fixer.sandbox.wasi import WasiPolicy, WasiSandbox
from python_fixer.rewards import behavior_reward
from scripts.grpo_local_scoring import _read_candidates, _validation_ids


def make_sandbox(cfg, *, validation=False):
    sandbox = WasiSandbox(WasiPolicy(cfg['sandbox']['runtime_dir'],
                                 wall_seconds=60 if validation else 5,
                                 cpu_seconds=30 if validation else 2))
    # Compile once outside every candidate's timed window.
    sandbox.warm()
    return sandbox


def isolation_preflight(sandbox):
    # Operator probes bypass the AST filter to check the WASI capability boundary.
    source = '''import json,os,sys
checks={}
checks['host_files_denied']=not os.path.exists('/etc/passwd')
checks['gpu_denied']=not os.path.exists('/dev/nvidia0')
checks['no_inherited_env']='PF_SECRET_SENTINEL' not in os.environ
try:
    open('/usr/local/wasi-write-probe','w').write('x')
    checks['stdlib_readonly']=False
except OSError: checks['stdlib_readonly']=True
try:
    import socket
    socket.socket()
    checks['network_denied']=False
except (ImportError,OSError,AttributeError): checks['network_denied']=True
print(json.dumps(checks))'''
    import os
    previous = os.environ.get('PF_SECRET_SENTINEL')
    os.environ['PF_SECRET_SENTINEL'] = 'host-only'
    try:
        result = sandbox.run_program(source)
    finally:
        if previous is None: os.environ.pop('PF_SECRET_SENTINEL', None)
        else: os.environ['PF_SECRET_SENTINEL'] = previous
    if result['status'] != 'OK':
        raise RuntimeError(f"WASI capability probe failed: {result}")
    checks = json.loads(result['stdout'])
    checks['timeout_enforced'] = sandbox.run_program('while True: pass', wall_seconds=.3, cpu_seconds=.2)['status'] == 'TIMEOUT'
    checks['memory_enforced'] = sandbox.run_program("x=bytearray(1024*1024*1024)")['status'] != 'OK'
    checks['output_enforced'] = sandbox.run_program("print('x'*100000)")['status'] == 'RESOURCE_LIMIT'
    if not all(checks.values()):
        raise RuntimeError(f'WASI isolation checks failed: {checks}')
    return {'status': 'PASS', 'checks': checks, 'runtime_identity': sandbox.policy.image,
            'policy_sha256': sandbox.policy.sha256}


class WasiTrainScorer:
    def __init__(self, rows, cfg):
        self.sandbox = make_sandbox(cfg)
        self.sandbox.available()
        self.gateway = Gateway(self.sandbox, rows, suite_role='train_reward',
                               concurrency=cfg['sandbox'].get('reward_workers', 4))
        self.run_id = 'grpo-wasi-' + str(uuid.uuid4())

    def __call__(self, problem_id, source):
        request = {'schema_version': 1, 'request_id': str(uuid.uuid4()), 'run_id': self.run_id,
                   'problem_id': problem_id, 'candidate_sha256': hashlib.sha256(source.encode()).hexdigest(),
                   'candidate_source': source, 'suite_role': 'train_reward', 'limits_profile': 'python-pure-v1'}
        outcome = self.gateway.handle(request)
        row = self.gateway.rows[problem_id]
        value = behavior_reward(outcome, expected_bindings={
            'request_id': request['request_id'], 'candidate_sha256': request['candidate_sha256'],
            'suite_sha256': row['test_suite_sha256'], 'image_digest': self.sandbox.policy.image,
            'policy_sha256': self.sandbox.policy.sha256})
        return float(value), outcome


def score_validation_candidates(validation_jsonl, candidates_path, cfg, *, seed, step, run_id,
                                parent_evaluation_run_id=''):
    rows = load_problems(validation_jsonl)
    ids = _validation_ids(validation_jsonl, rows)
    candidates = _read_candidates(candidates_path, ids)
    sandbox = make_sandbox(cfg, validation=True)
    sandbox.available()
    details = []
    for row, candidate in zip(rows, candidates):
        extracted = extract_module(candidate['completion'])
        if extracted.status != 'VALID':
            result = {'status': 'INVALID_OUTPUT', 'solved': False}
        else:
            suite = execute_suite(sandbox, row, extracted.module.decode())
            if suite['status'] == 'INTERNAL_ERROR':
                raise RuntimeError('WASI validation infrastructure failed')
            result = {'status': suite['status'],
                      'solved': suite['status'] == 'OK' and len(suite['passed_ids']) == len(row['tests']),
                      'passed_tests': len(suite['passed_ids']), 'total_tests': len(row['tests'])}
        details.append({'problem_id': row['problem_id'], 'candidate_sha256': candidate['candidate_sha256'], **result})
    solved = sum(d['solved'] for d in details)
    return {'evidence_kind': 'EXPLORATORY_WASI_GREEDY_VALIDATION',
            'evaluation_run_id': str(uuid.uuid4()), 'parent_evaluation_run_id': parent_evaluation_run_id,
            'training_run_id': run_id, 'split': 'validation', 'seed': seed, 'step': step,
            'problems': 32, 'solved': solved, 'pass_at_1': solved / 32,
            'policy_sha256': sandbox.policy.sha256, 'runtime_identity': sandbox.policy.image,
            'candidate_file_sha256': hashlib.sha256(Path(candidates_path).read_bytes()).hexdigest(),
            'results': details}
