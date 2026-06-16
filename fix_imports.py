file_path = "src/unmix_spectral.py"
with open(file_path, "r") as f:
    lines = f.readlines()

import_lines = []
for i, line in enumerate(lines):
    if line.startswith("import") or line.startswith("from"):
        import_lines.append(i)

# Insert after the last top-level import
last_import_idx = import_lines[-1] if import_lines else 0

torch_check = """
try:
    import torch
    has_torch = True
except ImportError:
    has_torch = False
"""

lines.insert(last_import_idx + 1, torch_check)

with open(file_path, "w") as f:
    f.writelines(lines)
