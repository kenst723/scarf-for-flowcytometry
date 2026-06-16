file_path = "src/unmix_spectral.py"
with open(file_path, "r") as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if "if scatter_neg is not None and len(scatter_neg) > 0 and scatter_neg.shape[1] > 0:" in line:
        line = line.replace("if scatter_neg is not None and len(scatter_neg) > 0 and scatter_neg.shape[1] > 0:", "if False: # DISABLED MLP PREDICTOR FOR NOW")
    new_lines.append(line)

with open(file_path, "w") as f:
    f.writelines(new_lines)

print("MLP Disabled!")
