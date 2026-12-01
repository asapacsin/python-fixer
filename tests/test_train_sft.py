"""Exercise launch orchestration without loading weights or using a GPU."""
import json
import tempfile
import unittest
from pathlib import Path
from scripts.train_sft import ROOT, run


class LaunchTests(unittest.TestCase):
    def exercise(self, terminal_status):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            config = json.loads((ROOT / 'configs/sft-launch.example.json').read_text())
            config.update(hourly_cost_yuan=20, launch_dir=str(base / 'launch'),
                          run_dir_template=str(base / '{run_id}'))
            path = base / 'config.json'
            path.write_text(json.dumps(config))
            calls = []

            def execute(argv, **kwargs):
                calls.append(argv)
                self.assertGreater(kwargs['timeout'], 0)
                if argv[1].endswith('run_sft_validation_remote.py'):
                    seed = argv[argv.index('--seed') + 1]
                    output = Path(argv[argv.index('--output') + 1])
                    output.write_text(json.dumps({'solved': 18, 'evaluation_run_id': seed}))
                else:
                    directory = Path(argv[argv.index('--run-dir') + 1])
                    directory.mkdir()
                    parent = json.loads(Path(argv[argv.index('--parent-report') + 1]).read_text())
                    tail = argv[argv.index('--validation-command') + 1:]
                    self.assertEqual(tail[tail.index('--step') + 1], '{step}')
                    self.assertEqual(tail[tail.index('--seed') + 1], '{seed}')
                    expanded = [p.format(seed=17, step=25, adapter='saved', output='score',
                                         candidates='candidates', parent_evaluation_run_id=parent['evaluation_run_id'])
                                for p in tail]
                    self.assertEqual(expanded[expanded.index('--step') + 1], '25')
                    self.assertEqual(tail[tail.index('--run-id') + 1], directory.name)
                    self.assertLess(float(argv[argv.index('--spend-ceiling-yuan') + 1]), 170)
                    (directory / 'run-manifest.json').write_text(json.dumps({'status': terminal_status}))

            code = run(path, execute=execute)
            record = json.loads((base / 'launch/launch-record.json').read_text())
            return code, record, len(calls)

    def test_runs_three_seeds_with_dynamic_validation(self):
        code, record, calls = self.exercise('VALIDATION_PLATEAU')
        self.assertEqual(code, 0)
        self.assertEqual(calls, 6)
        self.assertEqual([r['seed'] for r in record['seed_runs']], [17, 29, 43])

    def test_budget_stop_does_not_claim_completed_training(self):
        code, record, calls = self.exercise('SPEND_CEILING')
        self.assertEqual(code, 1)
        self.assertEqual(calls, 2)
        self.assertEqual(record['status'], 'INTERRUPTED_OR_FAILED')
        self.assertEqual(record['current_seed'], 17)


if __name__ == '__main__':
    unittest.main()
