import re

file_path = "analysis/run_pipeline.py"
with open(file_path, "r") as f:
    content = f.read()

old_str = "choices=['poisson', 'poisson_glm', 'scarf', 'autoencoder', 'transformer']"
new_str = "choices=['poisson', 'poisson_glm', 'ols', 'scarf', 'autoencoder', 'transformer']"

content = content.replace(old_str, new_str)

with open(file_path, "w") as f:
    f.write(content)
print("Updated argparse choices!")
