import argparse
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from balance_env import BalanceEnv


class TrainingDefaultsTests(unittest.TestCase):
    def test_condition_defaults_match_selected_run(self):
        self.assertEqual(BalanceEnv.DEFAULT_OBSERVATION, ("cp", "cv", "rp"))
        self.assertEqual(BalanceEnv.DEFAULT_NET_ARCH, (128, 128))
        self.assertEqual(BalanceEnv.DEFAULT_ACTION_HISTORY_STEPS, 2)
        self.assertEqual(BalanceEnv.DEFAULT_COM_PROGRESS_SCALE, 0.051)
        self.assertEqual(BalanceEnv.DEFAULT_OBSERVATION_DELAY, 0.02)
        self.assertEqual(BalanceEnv.DEFAULT_TIP_VELOCITY_WEIGHT, 0.115)
        self.assertEqual(BalanceEnv.DEFAULT_TIP_VELOCITY_SCALE, 0.1)
        self.assertEqual(BalanceEnv.DEFAULT_TIP_VELOCITY_COM_FADE_STRENGTH, 0.1)
        self.assertEqual(BalanceEnv.COM_OFFSET_TERMINATION_THRESHOLD, 0.05)

    def test_action_history_defaults_on_and_can_be_disabled(self):
        parser = argparse.ArgumentParser()
        BalanceEnv.add_action_history_argument(parser)

        self.assertTrue(parser.parse_args([]).action_history)
        self.assertTrue(parser.parse_args(["--action-history"]).action_history)
        self.assertFalse(parser.parse_args(["--no-action-history"]).action_history)

    def test_default_environment_includes_two_history_values(self):
        env = BalanceEnv()
        try:
            self.assertEqual(env.action_history_steps, 2)
            self.assertEqual(env.observation_space.shape, (5,))
        finally:
            env.close()

    def test_model_stem_and_default_evaluation_path_match_training_name(self):
        expected = (
            "balance_ppo_128x128_cp_cv_rp_cps0p051_tvw0p115_tvs0p1_"
            "tvfadecom0p05_tvcomfs0p1_ah2"
        )
        self.assertEqual(BalanceEnv.model_stem(), expected)

        previous_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                os.chdir(temp_dir)
                self.assertEqual(BalanceEnv.default_model_path(), expected + ".zip")
                Path(expected + ".zip").touch()
                self.assertEqual(BalanceEnv.default_model_path(), expected + ".zip")
                Path("balance_ppo.zip").touch()
                Path(expected + ".zip").unlink()
                self.assertEqual(BalanceEnv.default_model_path(), "balance_ppo.zip")
            finally:
                os.chdir(previous_cwd)

    def test_explicit_architecture_and_no_history_change_the_model_name(self):
        stem = BalanceEnv.model_stem(net_arch=(64, 32), action_history_steps=0)
        self.assertTrue(stem.startswith("balance_ppo_64x32_cp_cv_rp_"))
        self.assertFalse(stem.endswith("_ah2"))

    def test_default_environment_rejects_legacy_no_history_metadata(self):
        env = BalanceEnv.__new__(BalanceEnv)
        env.observation = BalanceEnv.DEFAULT_OBSERVATION
        env.action_history_steps = 2
        legacy_model = SimpleNamespace(
            observation_fields=BalanceEnv.DEFAULT_OBSERVATION,
            action_history_steps=0,
        )
        with self.assertRaisesRegex(ValueError, "Action-history mismatch"):
            env.check_model_observation(legacy_model)


if __name__ == "__main__":
    unittest.main()
