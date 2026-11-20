"""Embed the exact exporter in the small remote CLI launcher; no model work."""
from pathlib import Path
import ast
base=Path(__file__).resolve().parent
source=(base/"export_inference.py").read_text(encoding="utf8")
launcher=(base/"launch_export_inference.py").read_text(encoding="utf8")
placeholder="EXPORT_SOURCE = None  # Materialized by build_export_launcher.py before sending."
if placeholder not in launcher:raise ValueError("Unexpected launcher template")
output=launcher.replace(placeholder,"EXPORT_SOURCE = "+repr(source))
ast.parse(output)
(base/"export_inference_ready.py").write_text(output,encoding="utf8")
print("Inference exporter launcher parsed and materialized; not executed.")
