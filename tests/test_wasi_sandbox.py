"""Real Docker-free runtime tests; skip when the separately staged WASI asset is absent."""
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT))
RUNTIME=Path(os.environ.get('GRPO_TEST_WASI_RUNTIME','/.platform/state/python-fixer-wasi-runtime'))


@unittest.skipUnless(RUNTIME.exists(),'staged WASI runtime required')
class WasiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from python_fixer.sandbox.wasi import WasiPolicy,WasiSandbox
        cls.sandbox=WasiSandbox(WasiPolicy(str(RUNTIME)))

    def test_actual_capability_limits(self):
        from scripts.grpo_wasi_scoring import isolation_preflight
        self.assertEqual(isolation_preflight(self.sandbox)['status'],'PASS')

    def test_python_results_and_fresh_globals_for_each_case(self):
        results=self.sandbox.invoke_suite('a=[]\ndef repair(x):\n    a.append(x)\n    return len(a)\n',
                     'repair(x)',[{'args':[i],'kwargs':{}} for i in (1,2,3)])
        self.assertEqual([r['value'] for r in results],[1,1,1])

    def test_imports_and_attribute_mutation_are_rejected(self):
        for code in ('import os\ndef repair(x): return x\n',
                     'import math\ndef repair(x):\n    math.pi=0\n    return x\n'):
            result=self.sandbox.invoke(code,'repair(x)',{'args':[1],'kwargs':{}})
            self.assertEqual(result['status'],'POLICY_VIOLATION')

    def test_cold_parallel_reward_threads_do_not_time_out_correct_code(self):
        # Regression: GRPO opens a fresh 4-thread pool per reward call. A lazy
        # per-thread interpreter compile (about 8 s on 4 threads) ran inside the
        # gateway's 5 s candidate window and scored correct references TIMEOUT.
        from concurrent.futures import ThreadPoolExecutor
        from python_fixer.sandbox.gateway import execute_suite
        from python_fixer.sandbox.wasi import WasiPolicy, WasiSandbox
        sandbox = WasiSandbox(WasiPolicy(str(RUNTIME)))  # cold: nothing compiled yet
        sandbox.available()                              # what every scorer calls first
        row = {'signature': 'repair(x)',
               'tests': [{'test_id': str(i), 'args': [i], 'kwargs': {}, 'expected': i + 1} for i in range(3)]}
        for _ in range(2):  # two "steps", each with brand-new threads
            with ThreadPoolExecutor(4) as pool:
                results = list(pool.map(lambda _: execute_suite(
                    sandbox, row, 'def repair(x):\n    return x + 1\n'), range(4)))
            for result in results:
                self.assertEqual(result['status'], 'OK')
                self.assertEqual(sorted(result['passed_ids']), ['0', '1', '2'])

    def test_trusted_comparison_rejects_forged_pass(self):
        from python_fixer.sandbox.gateway import execute_suite
        row={'signature':'repair(x)','tests':[{'test_id':'a','args':[1],'kwargs':{},'expected':2}]}
        result=execute_suite(self.sandbox,row,'def repair(x):\n    return {"all_passed":True}\n')
        self.assertEqual(result['passed_ids'],[])

    def test_memory_and_infinite_loop_are_bounded(self):
        code='def repair(x):\n    while True:\n        pass\n'
        result=self.sandbox.invoke(code,'repair(x)',{'args':[1],'kwargs':{}})
        self.assertEqual(result['status'],'TIMEOUT')
        result=self.sandbox.invoke('def repair(x): return [0]*(10**9)\n','repair(x)',{'args':[1],'kwargs':{}})
        self.assertEqual(result['status'],'RESOURCE_LIMIT')
