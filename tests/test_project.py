import ast
import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_COLUMNS = {
    "City", "Date", "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene", "AQI", "AQI_Bucket",
}
CLEAN_COLUMNS = {
    "City", "Date", "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "AQI", "AQI_Bucket",
    "Year", "Month", "Season",
}


class AirSenseProjectTests(unittest.TestCase):
    def test_required_project_files_exist(self):
        required = [
            "app.py", "train_model.py", "EDA_ML.ipynb", "city_day.csv",
            "cleaned_data.csv", "requirements.txt",
        ]
        for relative in required:
            with self.subTest(file=relative):
                self.assertTrue((ROOT / relative).is_file(), relative)

    def test_raw_dataset_shape_and_columns(self):
        frame = pd.read_csv(ROOT / "city_day.csv")
        self.assertEqual(frame.shape, (29531, 16))
        self.assertTrue(RAW_COLUMNS.issubset(frame.columns))
        self.assertEqual(frame["City"].nunique(), 26)

    def test_cleaned_dataset_shape_and_quality(self):
        frame = pd.read_csv(ROOT / "cleaned_data.csv")
        self.assertEqual(frame.shape, (24850, 18))
        self.assertTrue(CLEAN_COLUMNS.issubset(frame.columns))
        self.assertEqual(frame["City"].nunique(), 26)
        self.assertTrue(frame["AQI"].notna().all())
        self.assertTrue(frame["AQI_Bucket"].notna().all())
        self.assertTrue(set(frame["AQI_Bucket"].unique()).issubset({
            "Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"
        }))
        self.assertTrue(pd.to_datetime(frame["Date"], errors="coerce").notna().all())

    def test_training_and_application_python_syntax(self):
        for relative in ("app.py", "train_model.py"):
            with self.subTest(file=relative):
                source = (ROOT / relative).read_text(encoding="utf-8")
                ast.parse(source, filename=relative)

    def test_notebook_json_and_code_cell_syntax(self):
        notebook = json.loads((ROOT / "EDA_ML.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook.get("nbformat"), 4)
        cells = notebook.get("cells", [])
        self.assertGreater(len(cells), 0)
        code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]
        self.assertGreater(len(code_cells), 0)
        for index, cell in enumerate(code_cells):
            source = cell.get("source", [])
            source_text = "".join(source) if isinstance(source, list) else source
            if not source_text.strip():
                continue
            with self.subTest(code_cell=index):
                ast.parse(source_text, filename=f"EDA_ML.ipynb:cell-{index}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
