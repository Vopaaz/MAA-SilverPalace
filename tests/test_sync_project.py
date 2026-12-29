import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.sync_project import sync_project
from silverpalace.hotel.options import HotelOptions
from silverpalace.training_options import DUNGEON_CATEGORIES, TrainingOptions


ASSETS = Path(__file__).resolve().parents[1] / "assets"


class SyncProjectTest(unittest.TestCase):
    def setUp(self):
        self.runtime = Path(self.enterContext(TemporaryDirectory())) / "runtime"
        sync_project(ASSETS, self.runtime)
        self.config = self.runtime / "config/mxu-MAA-SilverPalace.json"

    def test_first_sync_copies_project_and_disables_unattended_features(self):
        for source in ASSETS.rglob("*.json"):
            with self.subTest(source=source.name):
                destination = self.runtime / source.relative_to(ASSETS)
                self.assertEqual(destination.read_bytes(), source.read_bytes())
        settings = json.loads(self.config.read_bytes())["settings"]
        self.assertIs(settings["onboardingCompleted"], True)
        for key in ("sidePanelExpanded", "autoRunOnLaunch", "webServerEnabled", "allowLanAccess", "scheduledUpdateCheckEnabled"):
            self.assertIs(settings[key], False)

    def test_resync_refreshes_tasks_without_overwriting_user_configuration(self):
        custom = '{"instances":[{"name":"我的配置"}], "settings":{"theme":"dark"}}\r\n'.encode()
        self.config.write_bytes(custom)
        task = Path("tasks/StartGame.json")
        (self.runtime / task).write_bytes(b"{}")
        sync_project(ASSETS, self.runtime)
        self.assertEqual(self.config.read_bytes(), custom)
        self.assertEqual((self.runtime / task).read_bytes(), (ASSETS / task).read_bytes())

    def test_rejects_malformed_json_before_replacing_the_destination(self):
        assets = self.runtime.parent / "invalid"
        assets.mkdir()
        (assets / "interface.json").write_bytes(b"{")
        with self.assertRaises(json.JSONDecodeError):
            sync_project(assets, self.runtime)
        self.assertEqual((self.runtime / "interface.json").read_bytes(), (ASSETS / "interface.json").read_bytes())


class CoreProjectBindingsTest(unittest.TestCase):
    def setUp(self):
        runtime = Path(self.enterContext(TemporaryDirectory())) / "runtime"
        sync_project(ASSETS, runtime)
        self.interface = json.loads((runtime / "interface.json").read_bytes())
        imports = [json.loads((runtime / path).read_bytes()) for path in self.interface["import"]]
        parts = [self.interface, *imports]
        self.tasks = [task for part in parts for task in part.get("task", [])]
        self.presets = [preset for part in parts for preset in part.get("preset", [])]
        self.options = {key: value for part in parts for key, value in part.get("option", {}).items()}
        (resource,) = self.interface["resource"]
        self.pipeline = json.loads((runtime / resource["path"][0] / "pipeline/Core.json").read_bytes())

    def test_agent_uses_the_project_interpreter_and_entrypoint(self):
        agent = self.interface["agent"]
        self.assertEqual(Path(agent["child_exec"]), Path("../.venv/Scripts/python.exe"))
        entry = (ASSETS / agent["child_args"][-1]).resolve()
        self.assertEqual(entry, ASSETS.parent / "agent/main.py")
        self.assertTrue(entry.is_file())

    def test_win32_controller_can_connect_before_a_game_window_exists(self):
        self.assertEqual(self.interface["interface_version"], 2)
        (controller,) = self.interface["controller"]
        self.assertEqual(controller["type"], "Win32")
        self.assertIs(controller["win32"]["deferred_binding"], True)
        self.assertNotIn("window_regex", controller["win32"])
        self.assertNotIn("class_regex", controller["win32"])

    def test_only_start_is_enabled_by_default_in_task_list_and_core_preset(self):
        expected = [
            ("StartGame", True),
            ("CollectPropertyIncome", False),
            ("RunTraining", False),
            ("RunCoffeeWorkshop", False),
            ("RunHotel", False),
            ("CollectWarrantRewards", False),
            ("CollectCityRoamingRewards", False),
            ("CollectMailRewards", False),
            ("CloseGame", False),
        ]
        self.assertEqual([(task["name"], task["default_check"]) for task in self.tasks], expected)
        core = next(preset for preset in self.presets if preset["name"] == "Core")
        self.assertEqual([(task["name"], task["enabled"]) for task in core["task"]], expected)

    def test_tasks_invoke_separate_actions_without_chaining(self):
        for task in self.tasks:
            with self.subTest(task=task["name"]):
                node = self.pipeline[task["entry"]]
                self.assertEqual(node["recognition"], "DirectHit")
                self.assertEqual(node["action"], "Custom")
                self.assertEqual(node["custom_action"], task["name"])
                self.assertFalse(node.get("next"))

    def test_start_accepts_an_optional_file_and_one_window_mode(self):
        start = next(task for task in self.tasks if task["name"] == "StartGame")
        self.assertCountEqual(start["option"], ["ClientPath", "WindowMode"])
        client = self.options["ClientPath"]
        self.assertEqual(client["type"], "input")
        (path,) = client["inputs"]
        self.assertEqual(path["input_type"], "file")
        self.assertEqual(path["default"], "")
        params = client["pipeline_override"][start["entry"]]["custom_action_param"]
        self.assertEqual(params["client_path"], "{" + path["name"] + "}")
        mode = self.options["WindowMode"]
        self.assertEqual(mode["type"], "select")
        self.assertEqual([case["name"] for case in mode["cases"]], ["Windowed1080p"])
        self.assertEqual(mode["default_case"], "Windowed1080p")

    def test_collection_tasks_have_no_options_or_parameters(self):
        for name in ("CollectPropertyIncome", "CollectWarrantRewards", "CollectCityRoamingRewards", "CollectMailRewards"):
            with self.subTest(task=name):
                collect = next(task for task in self.tasks if task["name"] == name)
                self.assertEqual(collect["entry"], name)
                self.assertEqual(collect["group"], ["Core"])
                self.assertFalse(collect.get("option"))
                self.assertEqual(self.pipeline[name]["custom_action_param"], {})

    def test_coffee_limit_is_only_visible_for_a_fixed_budget(self):
        task = next(task for task in self.tasks if task["name"] == "RunCoffeeWorkshop")
        self.assertEqual(task["option"], ["CoffeeBudget"])
        budget = self.options["CoffeeBudget"]
        all_points, fixed = budget["cases"]
        self.assertEqual(budget["default_case"], all_points["name"])
        self.assertNotIn("option", all_points)
        self.assertEqual(all_points["pipeline_override"]["RunCoffeeWorkshop"]["attach"], {"limit": 0})
        self.assertEqual(self.pipeline["RunCoffeeWorkshop"]["attach"], {"limit": 0})
        amount = self.options[fixed["option"][0]]
        self.assertEqual(amount["inputs"][0]["default"], "20")
        self.assertEqual(amount["pipeline_override"]["RunCoffeeWorkshop"]["attach"], {"limit": "{limit}"})

    def test_hotel_limit_controls_reward_and_stop_options(self):
        task = next(task for task in self.tasks if task["name"] == "RunHotel")
        self.assertFalse(task["default_check"])
        self.assertEqual(task["option"], ["HotelWing", "HotelDifficulty", "HotelRunLimit"])
        unlimited, fixed, weekly = self.options["HotelRunLimit"]["cases"]
        self.assertEqual(self.options["HotelRunLimit"]["default_case"], weekly["name"])
        self.assertEqual(weekly["option"], ["HotelClaimRewards"])
        self.assertEqual(fixed["option"], ["HotelRunCount", "HotelClaimRewards"])
        self.assertEqual(unlimited["option"], ["HotelRequiredRewards", "HotelEnergy", "HotelRequiredStop"])
        for name in ("HotelRequiredRewards", "HotelRequiredStop"):
            self.assertEqual(self.options[name]["default_case"], "Yes")
            self.assertEqual([c["name"] for c in self.options[name]["cases"]], ["Yes"])
        self.assertEqual(self.options["HotelClaimRewards"]["cases"][0]["option"], ["HotelEnergy", "HotelStopAfterClaims"])
        self.assertEqual(self.options["HotelClaimRewards"]["default_case"], "No")
        self.assertEqual(self.options["HotelStopAfterClaims"]["default_case"], "No")
        self.assertEqual(self.options["HotelRunCount"]["inputs"][0]["default"], "1")
        self.assertEqual(self.options["HotelWing"]["default_case"], "Auto")
        self.assertIn("最高已解锁", self.options["HotelDifficulty"]["description"])
        default = self.pipeline["RunHotel"]["attach"]
        self.assertEqual(HotelOptions.from_params(default), HotelOptions("auto", "auto", "weekly", 0, False))
        overrides = unlimited["pipeline_override"]["RunHotel"]["attach"]
        self.assertEqual(HotelOptions.from_params({**default, **overrides, "claims": "all"}),
                         HotelOptions("auto", "auto", "unlimited", None, True))

    def test_all_hotel_configuration_paths_set_complete_parameters(self):
        def combinations(names):
            for parts in product(*(variants(name) for name in names)):
                yield {key: value for part in parts for key, value in part.items()}

        def variants(name):
            option = self.options[name]
            for case in option.get("cases", [option]):
                params = case.get("pipeline_override", {}).get("RunHotel", {}).get("attach", {})
                inputs = {item["name"]: item["default"] for item in case.get("inputs", [])}
                values = {key: val.format(**inputs) if isinstance(val, str) else val for key, val in params.items()}
                for nested in combinations(case.get("option", [])):
                    yield {**values, **nested}

        task = next(task for task in self.tasks if task["name"] == "RunHotel")
        configs = [HotelOptions.from_params(params) for params in combinations(task["option"])]
        self.assertEqual(len(set(configs)), 4 * 9 * (2 + 5 + 5))
        for config in configs:
            if config.run_limit == "unlimited":
                self.assertTrue(config.stop_after_claims)
                self.assertNotEqual(config.claims, 0)

    def test_training_options_match_the_supported_catalogue(self):
        task = next(task for task in self.tasks if task["name"] == "RunTraining")
        self.assertEqual(task["option"], ["TrainingMode", "TrainingTier", "TrainingQuantity"])
        modes = self.options["TrainingMode"]["cases"]
        self.assertEqual([mode["label"] for mode in modes], ["指定副本", "跟随培养目标"])
        self.assertEqual(modes[0]["option"], ["TrainingCategory"])
        self.assertFalse(modes[1].get("option"))
        self.assertEqual(modes[1]["pipeline_override"]["RunTraining"]["attach"], {"dungeon": ""})
        categories = self.options["TrainingCategory"]["cases"]
        self.assertEqual(len(categories), 5)
        observed = []
        for category in categories:
            key, = category["option"]
            for case in self.options[key]["cases"]:
                dungeon = case["pipeline_override"]["RunTraining"]["attach"]["dungeon"]
                self.assertIn(dungeon, case["label"])
                observed.append((dungeon, category["label"]))
        self.assertCountEqual(observed, DUNGEON_CATEGORIES.items())

    def test_training_defaults_and_budget_are_scoped_to_each_task(self):
        defaults = self.pipeline["RunTraining"]["attach"]
        self.assertEqual(TrainingOptions.from_params(defaults), TrainingOptions("实战锻炼", None, 1))
        tiers = self.options["TrainingTier"]["cases"]
        self.assertEqual(self.options["TrainingTier"]["default_case"], "HighestUnlocked")
        self.assertEqual(tiers[0]["name"], "HighestUnlocked")
        self.assertEqual(tiers[0]["label"], "最高已解锁")
        self.assertEqual([case["pipeline_override"]["RunTraining"]["attach"]["tier"] for case in tiers], list(range(7)))
        quantity = self.options["TrainingQuantity"]
        fixed, exhaustive = quantity["cases"]
        self.assertEqual(quantity["default_case"], fixed["name"])
        self.assertEqual(exhaustive["pipeline_override"]["RunTraining"]["attach"], {"claims": 0})
        self.assertFalse(exhaustive.get("option"))
        key, = fixed["option"]
        count, = self.options[key]["inputs"]
        self.assertEqual(count["default"], "1")
        self.assertEqual(count["pipeline_type"], "string")
        self.assertRegex("10", count["verify"])
        for invalid in ("", "0", "-1", "1.5"):
            self.assertNotRegex(invalid, count["verify"])

    def test_close_switch_passes_real_booleans_and_defaults_to_fullscreen(self):
        close = next(task for task in self.tasks if task["name"] == "CloseGame")
        self.assertEqual(close["option"], ["FullscreenAfterExit"])
        switch = self.options["FullscreenAfterExit"]
        self.assertEqual(switch["type"], "switch")
        self.assertEqual(switch["default_case"], "Yes")
        self.assertIs(self.pipeline[close["entry"]]["custom_action_param"]["fullscreen"], True)
        self.assertCountEqual([case["name"] for case in switch["cases"]], ["Yes", "No"])
        for case in switch["cases"]:
            override = case["pipeline_override"]
            self.assertEqual(list(override), [close["entry"]])
            self.assertIs(override[close["entry"]]["custom_action_param"]["fullscreen"], case["name"] == "Yes")
