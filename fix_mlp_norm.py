import re

file_path = "src/unmix_spectral.py"
with open(file_path, "r") as f:
    content = f.read()

torch_class_old = """                class TorchAFPredictor:
                    def __init__(self, epochs=1000, lr=0.005):
                        self.epochs = epochs
                        self.lr = lr
                        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                        self.model = AFPredictorMLP().to(self.device)
                        
                    def fit(self, X, Y):
                        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
                        Y_t = torch.tensor(Y, dtype=torch.float32, device=self.device)
                        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
                        criterion = torch.nn.MSELoss()
                        print(f"      [AF Predictor] Training PyTorch MLP on {self.device}...")
                        for epoch in range(self.epochs):
                            self.model.train()
                            optimizer.zero_grad()
                            pred = self.model(X_t)
                            loss = criterion(pred, Y_t)
                            loss.backward()
                            optimizer.step()
                            if (epoch + 1) % 100 == 0 or epoch == 0:
                                print(f"      [AF Predictor] Epoch {epoch+1:4d}/{self.epochs} - MSE Loss: {loss.item():.4f}")
                                
                    def predict(self, X):
                        self.model.eval()
                        with torch.no_grad():
                            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
                            return self.model(X_t).cpu().numpy()"""

torch_class_new = """                class TorchAFPredictor:
                    def __init__(self, epochs=1000, lr=0.005):
                        self.epochs = epochs
                        self.lr = lr
                        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                        self.model = AFPredictorMLP().to(self.device)
                        self.y_scaler = StandardScaler()
                        
                    def fit(self, X, Y):
                        # 正規化（標準化）を行うことで学習を安定化し、すべての波長・細胞に公平に学習させる
                        Y_scaled = self.y_scaler.fit_transform(Y)
                        
                        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
                        Y_t = torch.tensor(Y_scaled, dtype=torch.float32, device=self.device)
                        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
                        criterion = torch.nn.MSELoss()
                        print(f"      [AF Predictor] Training PyTorch MLP on {self.device} (Target Normalized)...")
                        for epoch in range(self.epochs):
                            self.model.train()
                            optimizer.zero_grad()
                            pred = self.model(X_t)
                            loss = criterion(pred, Y_t)
                            loss.backward()
                            optimizer.step()
                            if (epoch + 1) % 100 == 0 or epoch == 0:
                                print(f"      [AF Predictor] Epoch {epoch+1:4d}/{self.epochs} - Scaled MSE Loss: {loss.item():.4f}")
                                
                    def predict(self, X):
                        self.model.eval()
                        with torch.no_grad():
                            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
                            pred_scaled = self.model(X_t).cpu().numpy()
                            # 予測結果を元の光子数のスケールに戻す
                            return self.y_scaler.inverse_transform(pred_scaled)"""

content = content.replace(torch_class_old, torch_class_new)

sklearn_old = """            else:
                from sklearn.neural_network import MLPRegressor
                self.af_predictor = MLPRegressor(
                    hidden_layer_sizes=(128, 128),
                    activation='relu',
                    solver='adam',
                    max_iter=500,
                    random_state=42,
                    early_stopping=True,
                    validation_fraction=0.1,
                    verbose=True
                )
                self.af_predictor.fit(scatter_neg_scaled, X_neg)
                print("      [AF Predictor] Trained sklearn MLPRegressor on FSC/SSC features.")"""

sklearn_new = """            else:
                from sklearn.neural_network import MLPRegressor
                from sklearn.pipeline import Pipeline
                self.af_predictor = Pipeline([
                    ('scaler', StandardScaler()),
                    ('mlp', MLPRegressor(
                        hidden_layer_sizes=(128, 128),
                        activation='relu',
                        solver='adam',
                        max_iter=500,
                        random_state=42,
                        early_stopping=True,
                        validation_fraction=0.1,
                        verbose=True
                    ))
                ])
                # pipeline in sklearn handles scaling of X, but for Y we must use TransformedTargetRegressor
                from sklearn.compose import TransformedTargetRegressor
                self.af_predictor = TransformedTargetRegressor(
                    regressor=self.af_predictor.named_steps['mlp'],
                    transformer=StandardScaler()
                )
                self.af_predictor.fit(scatter_neg_scaled, X_neg)
                print("      [AF Predictor] Trained sklearn MLPRegressor (with Target Scaling) on FSC/SSC features.")"""

content = content.replace(sklearn_old, sklearn_new)

with open(file_path, "w") as f:
    f.write(content)

print("Normalization updates applied!")
