import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import refinement_training
import train
import train_core
import train_refinement


class TrainingEntrypointTests(unittest.TestCase):
    def test_entrypoints_stop_before_data_or_output_without_objective(self):
        for module in (train, train_core, train_refinement):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'run'
                args = argparse.Namespace(output=str(output), output_dir=str(output))
                parser_patch = (patch.object(train_core, 'parse_args', return_value=args)
                                if module is train_core else
                                patch.object(argparse.ArgumentParser, 'parse_args', return_value=args))
                with parser_patch:
                    with self.assertRaisesRegex(RuntimeError, 'objective callable is required'):
                        module.main()
                self.assertFalse(output.exists())

    def test_low_level_trainers_stop_before_model_access_without_objective(self):
        with self.assertRaisesRegex(RuntimeError, 'objective callable is required'):
            train.train_epoch(None, None, None, None, 1)
        with self.assertRaisesRegex(RuntimeError, 'objective callable is required'):
            refinement_training.train(None, None, None, None, None, 'check')


if __name__ == '__main__':
    unittest.main()
