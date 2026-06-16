import re

file_path = "src/unmix_spectral.py"
with open(file_path, "r") as f:
    content = f.read()

# Extract the block to replace
start_marker = "            if has_torch:"
end_marker = "            else:"

start_idx = content.find(start_marker)
end_idx = content.find(end_marker)

old_block = content[start_idx:end_idx]

new_block = """            if has_torch:
                class AFPredictorMLP(torch.nn.Module):
                    def __init__(self, input_dim, output_dim, hidden_layers=[256, 256], dropout_rate=0.2):
                        super().__init__()
                        layers = []
                        prev_dim = input_dim
                        for h_dim in hidden_layers:
                            layers.append(torch.nn.Linear(prev_dim, h_dim))
                            layers.append(torch.nn.BatchNorm1d(h_dim))
                            layers.append(torch.nn.ReLU())
                            if dropout_rate > 0:
                                layers.append(torch.nn.Dropout(dropout_rate))
                            prev_dim = h_dim
                        layers.append(torch.nn.Linear(prev_dim, output_dim))
                        self.net = torch.nn.Sequential(*layers)
                        
                    def forward(self, x):
                        return self.net(x)

                class TorchAFPredictor:
                    def __init__(self, n_trials=5, epochs=800):
                        self.n_trials = n_trials
                        self.epochs = epochs
                        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                        self.best_model = None
                        self.y_scaler = StandardScaler()
                        
                    def fit(self, X, Y):
                        import copy
                        import random
                        Y_scaled = self.y_scaler.fit_transform(Y)
                        
                        # Train/Validation Split (90% Train, 10% Val)
                        indices = np.arange(len(X))
                        np.random.seed(42)
                        np.random.shuffle(indices)
                        split_idx = int(len(X) * 0.9)
                        train_idx, val_idx = indices[:split_idx], indices[split_idx:]
                        
                        X_train_t = torch.tensor(X[train_idx], dtype=torch.float32, device=self.device)
                        Y_train_t = torch.tensor(Y_scaled[train_idx], dtype=torch.float32, device=self.device)
                        X_val_t = torch.tensor(X[val_idx], dtype=torch.float32, device=self.device)
                        Y_val_t = torch.tensor(Y_scaled[val_idx], dtype=torch.float32, device=self.device)
                        
                        # Randomly generate hyperparameter combinations
                        random.seed(42)
                        trials = []
                        for _ in range(self.n_trials):
                            n_layers = random.choice([2, 3, 4])
                            hidden_layers = [random.choice([128, 256, 512]) for _ in range(n_layers)]
                            hidden_layers.sort(reverse=True) # Wide at start, narrow at end
                            lr = random.choice([0.01, 0.005, 0.001])
                            dropout = random.choice([0.1, 0.2, 0.3])
                            trials.append({'hidden_layers': hidden_layers, 'lr': lr, 'dropout': dropout})
                            
                        best_val_loss = float('inf')
                        best_model_state = None
                        
                        print(f"      [AF Predictor] Starting HP Search ({self.n_trials} trials) on {self.device}...")
                        criterion = torch.nn.MSELoss()
                        
                        for i, hp in enumerate(trials):
                            model = AFPredictorMLP(X.shape[1], Y.shape[1], 
                                                   hidden_layers=hp['hidden_layers'], 
                                                   dropout_rate=hp['dropout']).to(self.device)
                            optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'])
                            
                            for epoch in range(self.epochs):
                                model.train()
                                optimizer.zero_grad()
                                pred = model(X_train_t)
                                loss = criterion(pred, Y_train_t)
                                loss.backward()
                                optimizer.step()
                                
                            model.eval()
                            with torch.no_grad():
                                val_pred = model(X_val_t)
                                val_loss = criterion(val_pred, Y_val_t).item()
                                
                            print(f"        Trial {i+1}/{len(trials)} | Layers: {hp['hidden_layers']}, LR: {hp['lr']}, Drop: {hp['dropout']} -> Val Loss: {val_loss:.4f}")
                            
                            if val_loss < best_val_loss:
                                best_val_loss = val_loss
                                best_model_state = copy.deepcopy(model.state_dict())
                                self.best_model = model
                                
                        print(f"      [AF Predictor] ★ Selected Best Model with Val Loss: {best_val_loss:.4f} ★")
                        self.best_model.load_state_dict(best_model_state)
                        
                    def predict(self, X):
                        self.best_model.eval()
                        with torch.no_grad():
                            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
                            pred_scaled = self.best_model(X_t).cpu().numpy()
                            return self.y_scaler.inverse_transform(pred_scaled)

                self.af_predictor = TorchAFPredictor()
                self.af_predictor.fit(scatter_neg_scaled, X_neg)
"""

content = content[:start_idx] + new_block + content[end_idx:]

with open(file_path, "w") as f:
    f.write(content)

print("Hyperparameter Search updates applied!")
