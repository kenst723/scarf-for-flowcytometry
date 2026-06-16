import re

file_path = "src/unmix_spectral.py"
with open(file_path, "r") as f:
    content = f.read()

torch_class_old = """                class AFPredictorMLP(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.net = torch.nn.Sequential(
                            torch.nn.Linear(scatter_neg_scaled.shape[1], 128),
                            torch.nn.ReLU(),
                            torch.nn.Linear(128, 128),
                            torch.nn.ReLU(),
                            torch.nn.Linear(128, X_neg.shape[1])
                        )
                    def forward(self, x):
                        return self.net(x)"""

torch_class_new = """                class AFPredictorMLP(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        # より複雑で表現力の高いモデル（幅を広げ、層を深くし、過学習防止のDropout等を追加）
                        self.net = torch.nn.Sequential(
                            torch.nn.Linear(scatter_neg_scaled.shape[1], 256),
                            torch.nn.BatchNorm1d(256),
                            torch.nn.ReLU(),
                            torch.nn.Dropout(0.2),
                            
                            torch.nn.Linear(256, 256),
                            torch.nn.BatchNorm1d(256),
                            torch.nn.ReLU(),
                            torch.nn.Dropout(0.2),
                            
                            torch.nn.Linear(256, 128),
                            torch.nn.BatchNorm1d(128),
                            torch.nn.ReLU(),
                            
                            torch.nn.Linear(128, X_neg.shape[1])
                        )
                    def forward(self, x):
                        return self.net(x)"""

content = content.replace(torch_class_old, torch_class_new)

with open(file_path, "w") as f:
    f.write(content)

print("Complex MLP updates applied!")
