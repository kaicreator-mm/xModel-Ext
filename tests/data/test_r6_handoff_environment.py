import os
import unittest
from unittest.mock import patch

from xmodel_ext.data.handoff import _bridge_env


class R6HandoffEnvironmentTests(unittest.TestCase):
    def test_windows_rclone_config_is_forwarded_without_secrets(self):
        with patch.dict(os.environ, {"APPDATA": r"C:\Users\example\AppData\Roaming", "RCLONE_CONFIG": r"D:\config\rclone.conf", "GEMINI_API_KEY": "not-forwarded"}, clear=True):
            env = _bridge_env()
        self.assertIn("APPDATA", env)
        self.assertIn("RCLONE_CONFIG", env)
        self.assertNotIn("GEMINI_API_KEY", env)


if __name__ == "__main__":
    unittest.main()
