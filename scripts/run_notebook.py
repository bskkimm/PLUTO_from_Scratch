"""Execute the offline notebook code in this fresh Python process."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
notebook = json.loads((root / "notebooks/pluto_e2e_walkthrough.ipynb").read_text())
namespace = {"__name__": "__notebook__"}
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        if cell["execution_count"] is not None or cell["outputs"]:
            raise ValueError("notebook must not contain saved execution outputs")
        exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
print("Notebook executed in a fresh process.")
