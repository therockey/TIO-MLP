import unittest

from tio_mlp.config import Config
from tio_mlp.experiments import SUITE_GROUPS, SUITES, _config_key, _expand_suites


class ExperimentsTest(unittest.TestCase):
    def test_groups_expand_without_duplicates(self):
        suites = _expand_suites(["zad5", "depth", "zad4"])
        self.assertEqual(suites[: len(SUITE_GROUPS["zad5"])], list(SUITE_GROUPS["zad5"]))
        self.assertEqual(len(suites), len(set(suites)))
        with self.assertRaises(ValueError):
            _expand_suites(["nie_ma_takiego"])

    def test_every_variant_builds_valid_config(self):
        base = Config()
        for suite, factory in SUITES.items():
            for variant in factory():
                with self.subTest(suite=suite, variant=variant.name):
                    base.replace(**variant.overrides).validate()

    def test_config_key_ignores_run_name(self):
        a = Config(name="a", seed=1)
        self.assertEqual(_config_key(a), _config_key(a.replace(name="b")))
        self.assertNotEqual(_config_key(a), _config_key(a.replace(seed=2)))

    def test_shared_dnn_config_is_identical_across_suites(self):
        base = Config()
        dnn = {
            _config_key(base.replace(**variant.overrides))
            for suite, name in (
                ("depth", "6L_bn_do0.2"),
                ("regularization", "bn_do0.2"),
                ("activation_deep", "relu"),
                ("training_strategy", "constant_lr"),
                ("dnn_vs_mlp", "dnn"),
            )
            for variant in SUITES[suite]()
            if variant.name == name
        }
        self.assertEqual(len(dnn), 1)


if __name__ == "__main__":
    unittest.main()
