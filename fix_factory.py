import re

file_path = "src/unmix_factory.py"
with open(file_path, "r") as f:
    content = f.read()

old_str = "    if method in ['poisson', 'poisson_glm']:"
new_str = "    if method in ['poisson', 'poisson_glm', 'ols']:"

content = content.replace(old_str, new_str)

with open(file_path, "w") as f:
    f.write(content)
print("Updated unmix_factory.py!")
