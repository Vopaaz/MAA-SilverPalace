import unittest

from silverpalace.training_options import DUNGEON_CATEGORIES, TrainingOptions


class TrainingOptionsTest(unittest.TestCase):
    def setUp(self):
        self.options = {"dungeon": "实战锻炼", "tier": 0, "claims": "1"}

    def test_all_dungeons_accept_an_explicit_tier_and_positive_count(self):
        self.assertEqual(len(DUNGEON_CATEGORIES), 26)
        for dungeon in DUNGEON_CATEGORIES:
            for tier in range(1, 7):
                with self.subTest(dungeon=dungeon, tier=tier):
                    params = {"dungeon": dungeon, "tier": tier, "claims": "5"}
                    self.assertEqual(TrainingOptions.from_params(params), TrainingOptions(dungeon, tier, 5))
                    self.assertEqual(params["claims"], "5")

    def test_follow_target_highest_unlocked_and_exhaustion_are_independent(self):
        follow = TrainingOptions.from_params({**self.options, "dungeon": "", "tier": 4})
        weekly = TrainingOptions.from_params({**self.options, "dungeon": "永恒与瞬息", "claims": 0})
        self.assertEqual(follow, TrainingOptions(None, 4, 1))
        self.assertEqual(weekly, TrainingOptions("永恒与瞬息", None, None))

    def test_invalid_input_never_enables_spending_all_energy(self):
        for claims in ("", "0", "00", "01", "5.0", "-1", "-0", True, False, None, -1, 2.5, [], {}):
            with self.subTest(claims=claims), self.assertRaises(ValueError):
                TrainingOptions.from_params({**self.options, "claims": claims})

    def test_invalid_dungeon_or_difficulty_does_not_fall_back(self):
        for dungeon in ("行装整顿", "Unknown", " ", "护卫", 0, None, []):
            with self.subTest(dungeon=dungeon), self.assertRaises(ValueError):
                TrainingOptions.from_params({**self.options, "dungeon": dungeon})
        for tier in (None, -1, 7, "0", 1.0, True, False):
            with self.subTest(tier=tier), self.assertRaises(ValueError):
                TrainingOptions.from_params({**self.options, "tier": tier})

    def test_missing_parameters_are_rejected(self):
        for key in self.options:
            with self.subTest(key=key), self.assertRaises(ValueError):
                TrainingOptions.from_params({name: value for name, value in self.options.items() if name != key})
        for options in (None, [], {}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                TrainingOptions.from_params(options)
