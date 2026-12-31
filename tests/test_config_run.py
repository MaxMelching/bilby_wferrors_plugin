# From https://git.ligo.org/lscsoft/bilby_pipe/-/blob/f897831954f01298a3dbbc07076fd5eeb7f0cba7/tests/complete_config_test.py

import os
import shutil
import tempfile
import unittest

import bilby_pipe
from bilby_pipe.utils import get_function_from_string_path


class TestMainInput(unittest.TestCase):
    def setUp(self):
        self.directory = os.path.abspath(os.path.dirname(__file__))
        self.outdir = tempfile.mkdtemp()

        self.parser = bilby_pipe.main.create_parser()

    def tearDown(self):
        shutil.rmtree(self.outdir)

    def test_complete_config_with_postprocessing(self):
        # self.run_test("tests/test_complete_config_with_postprocessing.ini")
        self.run_test(os.path.join(self.directory, "test_config.ini"))

    def run_test(self, inifile):
        args_list = [inifile, "--outdir", self.outdir]

        args, unknown_args = self.parser.parse_known_args(args_list)
        inputs = bilby_pipe.main.MainInput(args, unknown_args)

        bilby_pipe.main.write_complete_config_file(self.parser, args, inputs)
        complete_args_list = [self.outdir + f"/{inputs.label}_config_complete.ini"]
        complete_args, complete_unknown_args = self.parser.parse_known_args(
            complete_args_list
        )
        complete_inputs = bilby_pipe.main.MainInput(
            complete_args, complete_unknown_args
        )

        exclude_keys = ["ini"]

        self.assertEqual(inputs.detectors, complete_inputs.detectors)
        exclude_keys.append("detectors")

        self.assertEqual(inputs.injection_numbers, complete_inputs.injection_numbers)
        exclude_keys.append("injection_numbers")

        self.assertEqual(
            inputs.postprocessing_arguments, complete_inputs.postprocessing_arguments
        )
        exclude_keys.append("postprocessing_arguments")

        self.assertEqual(
            inputs.additional_transfer_paths, complete_inputs.additional_transfer_paths
        )
        exclude_keys.append("additional_transfer_paths")

        self.assertEqual(inputs.getenv, complete_inputs.getenv)
        exclude_keys.append("getenv")

        self.assertEqual(args.mode_array, complete_args.mode_array[0])
        exclude_keys.append("mode_array")

        self.assertEqual(args.scheduler_module, complete_args.scheduler_module[0])
        exclude_keys.append("scheduler_module")

        mismatched_keys = []
        if args != complete_args:
            for key in vars(args).copy():
                if key not in exclude_keys:
                    val = getattr(args, key)
                    complete_val = getattr(complete_args, key, "N/A")
                    if val != complete_val:
                        print(key, val, type(val), complete_val, type(complete_val))
                        mismatched_keys.append(key)
        self.assertEqual(len(mismatched_keys), 0)

        # The plugin functions given in the ini must be importable
        for key in ("frequency_domain_source_model", "conversion_function", "generation_function"):
            self.assertTrue(callable(get_function_from_string_path(getattr(complete_args, key))))


if __name__ == "__main__":
    unittest.main()
