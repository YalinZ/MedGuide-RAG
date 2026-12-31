"""Exercise Streamlit and the real CLI entry point with the same shared service."""

import io
import runpy
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from config import PROJECT_ROOT, Settings
from rag_service import RagService
from test_rag_service import answer_payload, fake_collection, response


class EntrypointTests(unittest.TestCase):
    def test_web_and_cli_display_identical_verified_answer_and_references(self):
        from streamlit.testing.v1 import AppTest

        service = RagService(
            Settings(api_key="fake-key"), fake_collection(),
            Mock(return_value=response(answer_payload())),
        )
        with patch("rag_service.get_service", return_value=service):
            output = io.StringIO()
            with patch("sys.argv", ["query.py", "alpha"]), redirect_stdout(output):
                runpy.run_path(str(PROJECT_ROOT / "query.py"), run_name="__main__")
            expected = output.getvalue().strip()
            app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
            self.assertEqual(len(app.exception), 0)
            app.chat_input[0].set_value("alpha").run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.session_state["messages"][-1]["content"], expected)
            self.assertTrue(any(item.value == expected for item in app.markdown))
            # Rerendering the history preserves all source citations.
            app.run()
            self.assertTrue(any(item.value == expected for item in app.markdown))


if __name__ == "__main__":
    unittest.main()
