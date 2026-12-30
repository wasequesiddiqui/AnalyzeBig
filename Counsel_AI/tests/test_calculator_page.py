import os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy
import pyarrow
from streamlit.testing.v1 import AppTest


def _calculator_editor():
    from datetime import date
    import pandas as pd
    import streamlit as st
    st.data_editor(pd.DataFrame({"Date": [date(2022, 1, 1)], "Amount": [0.0]}), num_rows="dynamic",
                   column_config={"Date": st.column_config.DateColumn()})


class CalculatorEditorTests(unittest.TestCase):
    def test_numpy_supports_pyarrow(self):
        self.assertGreaterEqual(int(numpy.__version__.split(".")[0]), 2)
        self.assertTrue(pyarrow.__version__)

    def test_data_editor_renders_without_import_error(self):
        at = AppTest.from_function(_calculator_editor, default_timeout=60)
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertGreater(len(at.get("arrow_data_frame")), 0)


if __name__ == "__main__":
    unittest.main()
