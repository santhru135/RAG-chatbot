import unittest

from ragchat.config import Settings
from ragchat.errors import ConfigError


class SettingsTests(unittest.TestCase):
    def test_defaults_without_any_environment(self):
        s = Settings.from_env({})
        self.assertIsNone(s.nvidia_api_key)  # original bug: missing key used to crash at import
        self.assertEqual((s.chunk_size, s.chunk_overlap, s.top_k), (800, 120, 5))
        self.assertEqual(s.embedder, "minilm")
        self.assertIsNone(s.min_dense_score)

    def test_key_is_stripped_and_blank_means_none(self):
        self.assertEqual(Settings.from_env({"NVIDIA_API_KEY": "  nvapi-x \n"}).nvidia_api_key, "nvapi-x")
        self.assertIsNone(Settings.from_env({"NVIDIA_API_KEY": "   "}).nvidia_api_key)

    def test_overrides_are_parsed(self):
        s = Settings.from_env({"RAGCHAT_TOP_K": "8", "RAGCHAT_MIN_DENSE_SCORE": "0.4",
                               "RAGCHAT_EMBEDDER": "HASHING", "RAGCHAT_MAX_UPLOAD_MB": "5"})
        self.assertEqual((s.top_k, s.min_dense_score, s.embedder, s.max_upload_bytes), (8, 0.4, "hashing", 5 * 1048576))

    def test_candidate_pool_never_smaller_than_top_k(self):
        s = Settings.from_env({"RAGCHAT_TOP_K": "15", "RAGCHAT_CANDIDATE_POOL": "5"})
        self.assertGreaterEqual(s.candidate_pool, s.top_k)

    def test_invalid_values_raise_actionable_errors(self):
        bad = [{"RAGCHAT_TOP_K": "many"}, {"RAGCHAT_TOP_K": "0"}, {"RAGCHAT_EMBEDDER": "gpt"},
               {"RAGCHAT_CHUNK_SIZE": "300", "RAGCHAT_CHUNK_OVERLAP": "300"}, {"RAGCHAT_MMR_LAMBDA": "2"}]
        for env in bad:
            with self.subTest(env=env):
                with self.assertRaises(ConfigError) as ctx:
                    Settings.from_env(env)
                self.assertIn("RAGCHAT_", ctx.exception.user_message)

    def test_settings_are_immutable(self):
        with self.assertRaises(Exception):
            Settings().top_k = 9  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
