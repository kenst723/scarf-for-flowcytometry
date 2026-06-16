"""
VAEベースの非線形スペクトルアンミキシング.

Negative (無染色) データで学習したVAEの潜在空間を使い、
染色サンプルの各細胞について「この細胞が無染色だったらどんなスペクトルだったか」を
非線形に推定し、色素成分を分離する。

線形モデル (OLS/Poisson GLM) が「1本の固定参照スペクトル S_AF」で全細胞を表現するのに対し、
VAEは「細胞ごとに異なるAF推定」を潜在空間を通じて行うことで、
細胞サイズや顆粒量による自家蛍光の非線形な変動を捉える。

アルゴリズム:
  [Training]  VAEをNegativeスペクトルで学習 → AFの正常変動範囲を潜在空間にエンコード
  [Inference] 各染色細胞 x に対し (z, c_stain) を同時最適化:
              minimize PoissonNLL(x | decode(z) + c_stain * S_Stain) + β * ||z||²
              → decode(z) が細胞ごとのAF推定、c_stain が色素強度
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class SpectralVAE(nn.Module):
    """
    スペクトルフローサイトメトリーデータ用の Variational Autoencoder.
    Negativeデータの自家蛍光スペクトルの多様体を潜在空間に学習する。

    Architecture:
        Encoder: n_channels → 128 → 64 → (mu, logvar) of latent_dim
        Decoder: latent_dim → 64 → 128 → n_channels (Softplus出力で非負保証)
    """

    def __init__(self, n_channels, latent_dim=10, hidden_dims=None):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [128, 64]

        self.n_channels = n_channels
        self.latent_dim = latent_dim

        # --- Encoder ---
        encoder_layers = []
        in_dim = n_channels
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.1),
            ])
            in_dim = h_dim
        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        # --- Decoder ---
        decoder_layers = []
        in_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.1),
            ])
            in_dim = h_dim
        decoder_layers.append(nn.Linear(hidden_dims[0], n_channels))
        decoder_layers.append(nn.Softplus())  # 非負制約: スペクトルは常に正
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + torch.randn_like(std) * std
        return mu  # テスト時は平均値を使用（決定的推論）

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


class VAEUnmixer:
    """
    VAEベースの非線形スペクトルアンミキシング.

    PoissonUnmixer と同じインターフェース (fit/transform/remove_stain_component) を持ち、
    unmix_factory から透過的に呼び出せる。

    Parameters
    ----------
    latent_dim : int
        VAE潜在空間の次元数. デフォルト10.
    epochs : int
        VAE学習のエポック数. デフォルト300.
    lr : float
        VAE学習のlearning rate. デフォルト1e-3.
    batch_size : int
        VAE学習のバッチサイズ. デフォルト512.
    beta : float
        KLダイバージェンスの重み (β-VAE). デフォルト1.0.
    inference_steps : int
        推論時（アンミキシング時）の最適化ステップ数. デフォルト200.
    inference_lr : float
        推論時の最適化learning rate. デフォルト0.01.
    inference_batch_size : int
        推論時のバッチサイズ (GPU OOM回避用). デフォルト5000.
    """

    def __init__(self, latent_dim=10, epochs=300, lr=1e-3, batch_size=512,
                 beta=1.0, inference_steps=200, inference_lr=0.01,
                 inference_batch_size=5000):
        if not HAS_TORCH:
            raise ImportError("VAEUnmixer requires PyTorch. Please install it.")

        self.latent_dim = latent_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.beta = beta
        self.inference_steps = inference_steps
        self.inference_lr = inference_lr
        self.inference_batch_size = inference_batch_size

        self.vae = None
        self.device = None

        # PoissonUnmixer互換アトリビュート
        self.S_AF = None
        self.S_Stain = None
        self.S = None
        self.slope = 0.0
        self.bg = 0.0
        self._tail_mask = None
        self._peak_mask = None

    def _compute_channel_masks(self):
        """S_Stainに基づいてテール/ピーク領域マスクを計算 (PoissonUnmixer互換)."""
        stain_threshold = 0.3 * np.max(self.S_Stain)
        self._peak_mask = self.S_Stain >= stain_threshold

        tail_candidates = self.S_Stain < 0.05 * np.max(self.S_Stain)
        if np.sum(tail_candidates) >= 4:
            self._tail_mask = tail_candidates
        else:
            self._tail_mask = np.zeros(len(self.S_AF), dtype=bool)
            self._tail_mask[-8:] = True

    # =========================================================================
    # Training
    # =========================================================================

    def _train_vae(self, X_neg):
        """VAEをNegativeデータで学習する."""
        n_channels = X_neg.shape[1]
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 再現性のためランダムシードを固定
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)

        self.vae = SpectralVAE(n_channels, self.latent_dim).to(self.device)

        X_t = torch.tensor(X_neg, dtype=torch.float32)
        dataset = TensorDataset(X_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = optim.Adam(self.vae.parameters(), lr=self.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=20, factor=0.5, min_lr=1e-6
        )

        epsilon = 1e-6
        best_loss = float('inf')
        best_state = None
        patience_counter = 0

        print(f"    [VAE] Training on {len(X_neg)} Negative cells "
              f"({n_channels}ch, z_dim={self.latent_dim}, β={self.beta})")
        print(f"    [VAE] Device: {self.device}, "
              f"epochs={self.epochs}, batch={self.batch_size}")

        self.vae.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            total_recon = 0.0
            total_kl = 0.0
            n_batches = 0

            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()

                recon, mu, logvar = self.vae(batch)

                # Poisson NLL reconstruction: sum(recon - x * log(recon))
                recon_safe = recon + epsilon
                batch_safe = torch.clamp(batch, min=0.0) + epsilon
                recon_loss = torch.sum(
                    recon_safe - batch_safe * torch.log(recon_safe)
                ) / batch.shape[0]

                # KL divergence: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
                kl_loss = -0.5 * torch.sum(
                    1 + logvar - mu.pow(2) - logvar.exp()
                ) / batch.shape[0]

                loss = recon_loss + self.beta * kl_loss
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                total_recon += recon_loss.item()
                total_kl += kl_loss.item()
                n_batches += 1

            avg_loss = total_loss / n_batches
            scheduler.step(avg_loss)

            if (epoch + 1) % 50 == 0 or epoch == 0:
                print(f"      Epoch {epoch + 1:4d}/{self.epochs}: "
                      f"Loss={avg_loss:.2f} "
                      f"(Recon={total_recon / n_batches:.2f}, "
                      f"KL={total_kl / n_batches:.2f})")

            # Early stopping
            if avg_loss < best_loss - 1e-4:
                best_loss = avg_loss
                patience_counter = 0
                best_state = {k: v.clone()
                              for k, v in self.vae.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= 50:
                    print(f"      Early stopping at epoch {epoch + 1}")
                    break

        if best_state is not None:
            self.vae.load_state_dict(best_state)
        self.vae.eval()
        print(f"    [VAE] ★ Training complete. Best loss: {best_loss:.2f}")

    def _estimate_s_stain(self, X_neg, X_stain):
        """S_Stainの参照スペクトルを推定する (PoissonUnmixer互換ロジック)."""
        # S_AF (正規化済み参照スペクトル)
        self.S_AF = np.median(X_neg, axis=0)
        self.S_AF = self.S_AF / (np.sum(self.S_AF) + 1e-9)

        # ピーク波長の特定: AF に対して最も比率が高い波長
        total_intensity = np.sum(X_stain, axis=1)
        bright_cells = X_stain[
            total_intensity >= np.percentile(total_intensity, 99)
        ]
        if len(bright_cells) == 0:
            bright_cells = X_stain

        S_bright = np.median(bright_cells, axis=0)
        ratios = S_bright / (self.S_AF + 1e-9)
        peak_idx = np.argmax(ratios)

        # ピーク波長の最頻値から典型的な染色細胞を抽出
        peak_values = X_stain[:, peak_idx]
        bright_half = peak_values[peak_values > np.median(peak_values)]
        if len(bright_half) == 0:
            bright_half = peak_values

        hist, bin_edges = np.histogram(bright_half, bins=50)
        max_bin_idx = np.argmax(hist)
        mode_val = (bin_edges[max_bin_idx] + bin_edges[max_bin_idx + 1]) / 2.0

        margin = (np.max(bright_half) - np.min(bright_half)) * 0.05
        stained_cells = X_stain[
            (peak_values >= mode_val - margin) &
            (peak_values <= mode_val + margin)
        ]
        if len(stained_cells) == 0:
            stained_cells = X_stain

        # S_Stainの初期推定: 染色細胞の中央値からAFを引く
        S_AF_unnorm = np.median(X_neg, axis=0)
        median_stained = np.median(stained_cells, axis=0)
        S_Stain = median_stained - S_AF_unnorm
        S_Stain = np.maximum(S_Stain, 0)
        S_Stain = S_Stain / (np.sum(S_Stain) + 1e-9)

        self.S_Stain = S_Stain
        self.S = np.column_stack((self.S_AF, self.S_Stain))
        self._compute_channel_masks()

    def fit(self, X_neg, X_stain, scatter_neg=None):
        """
        Negativeデータ(X_neg)でVAEを学習し、参照スペクトルと漏れ込み係数を推定する.

        Parameters
        ----------
        X_neg : ndarray, shape (n_neg, n_channels)
            ネガティブコントロール(未染色)のスペクトルデータ.
        X_stain : ndarray, shape (n_stain, n_channels)
            染色サンプルのスペクトルデータ.
        scatter_neg : ndarray, optional
            散乱光(FSC/SSC)データ (VAEでは未使用だが互換性のため受け取る).
        """
        # 1. VAEの学習 (Negativeデータのみ)
        self._train_vae(X_neg)

        # 2. S_Stain参照スペクトルの推定
        self._estimate_s_stain(X_neg, X_stain)

        # 3. Negative細胞での漏れ込み補正係数の計算
        print("    [VAE] Computing leakage correction from Negative data...")
        c_af, c_stain, _ = self._unmix_vae(X_neg)

        raw_slope = c_stain.mean() / (c_af.mean() + 1e-9)
        self.slope = max(raw_slope, 0.0)
        c_no_slope = c_stain - self.slope * c_af
        self.bg = np.median(c_no_slope)

        print(f"    [VAE] Leakage slope: {self.slope:.6f}, bg: {self.bg:.4f}")
        return self

    # =========================================================================
    # Inference (Unmixing)
    # =========================================================================

    def _unmix_vae(self, X):
        """
        VAEの潜在空間で最適化を行い、細胞ごとのAFスペクトルと色素係数を推定する.

        各細胞 x に対し (z, c_stain) を同時最適化:
          minimize PoissonNLL(x | decode(z) + c_stain × S_Stain) + β × ||z||²

        z が潜在空間上で「この細胞のAFパターン」を表現し、
        decode(z) がそのAFスペクトルの推定値となる。

        Returns
        -------
        c_af : ndarray, shape (N,)
            AF強度 (推定AFスペクトルの合計値).
        c_stain : ndarray, shape (N,)
            色素強度.
        af_spectra : ndarray, shape (N, n_channels)
            推定AFスペクトル (細胞ごとに異なる).
        """
        self.vae.eval()
        device = self.device
        S_Stain_t = torch.tensor(
            self.S_Stain, dtype=torch.float32, device=device
        )

        all_c_af = []
        all_c_stain = []
        all_af_spectra = []

        n_total = len(X)
        bs = self.inference_batch_size

        for start in range(0, n_total, bs):
            end = min(start + bs, n_total)
            X_batch = X[start:end]
            X_t = torch.tensor(X_batch, dtype=torch.float32, device=device)

            # --- 初期値の設定 (OLSによる推測) ---
            with torch.no_grad():
                # X = c_af * S_AF + c_stain * S_Stain
                S_mat = torch.stack([
                    torch.tensor(self.S_AF, dtype=torch.float32, device=device),
                    S_Stain_t
                ], dim=1) # (C, 2)
                # 擬似逆行列を使って線形アンミキシング (batch, C) @ (C, 2) -> (batch, 2)
                S_inv = torch.linalg.pinv(S_mat)
                c_ols = X_t @ S_inv.T
                c_stain_ols = c_ols[:, 1]
                c_stain_ols = torch.clamp(c_stain_ols, min=1e-3)

                # 未知のStainピークがエンコーダーを破壊しないよう、
                # OLS結果を引いた「仮のAFスペクトル」をエンコーダーに渡す
                af_residual = X_t - c_stain_ols[:, None] * S_Stain_t[None, :]
                af_residual = torch.clamp(af_residual, min=0.0)

                mu, _ = self.vae.encode(af_residual)
                z_init = mu.clone()

            # 最適化パラメータ
            # c_stain のスケールが100万単位になると Adam(lr=0.01) では動かないため、
            # OLSの初期値をスケールファクターとして持ち、O(1)のパラメータ w_stain_raw を最適化する
            scale_factor = c_stain_ols.clone()
            z = nn.Parameter(z_init)
            
            # softplus(0.54132) ≒ 1.0 となる初期値
            w_stain_raw = nn.Parameter(torch.full_like(c_stain_ols, 0.54132))

            optimizer = optim.Adam([z, w_stain_raw], lr=self.inference_lr)

            epsilon = 1e-6
            prev_loss = float('inf')
            patience_counter = 0

            for step in range(self.inference_steps):
                optimizer.zero_grad()

                af_est = self.vae.decode(z)           # (batch, C)
                # スケール復元
                c_stain = F.softplus(w_stain_raw) * scale_factor # (batch,)

                # 予測スペクトル: AF + Stain
                predicted = af_est + c_stain[:, None] * S_Stain_t[None, :]
                predicted_safe = torch.clamp(predicted, min=0.0) + epsilon
                X_safe = torch.clamp(X_t, min=0.0) + epsilon

                # Poisson NLL: sum(predicted - x * log(predicted))
                recon_loss = torch.sum(
                    predicted_safe - X_safe * torch.log(predicted_safe)
                )
                # 潜在空間の事前分布 (正規分布) による正則化
                prior_loss = 0.5 * torch.sum(z ** 2)

                loss = recon_loss + self.beta * prior_loss
                loss.backward()
                optimizer.step()

                # Early stopping
                current_loss = loss.item()
                if abs(prev_loss - current_loss) < 1e-4 * abs(prev_loss + 1e-9):
                    patience_counter += 1
                    if patience_counter >= 10:
                        break
                else:
                    patience_counter = 0
                prev_loss = current_loss

            with torch.no_grad():
                af_final = self.vae.decode(z)
                c_stain_final = F.softplus(w_stain_raw) * scale_factor
                c_af_final = af_final.sum(dim=1)

                all_c_af.append(c_af_final.cpu().numpy())
                all_c_stain.append(c_stain_final.cpu().numpy())
                all_af_spectra.append(af_final.cpu().numpy())

        return (
            np.concatenate(all_c_af),
            np.concatenate(all_c_stain),
            np.vstack(all_af_spectra),
        )

    # =========================================================================
    # Public API (PoissonUnmixer互換)
    # =========================================================================

    def transform(self, X, scatter_val=None):
        """アンミキシングを実行し、漏れ込み補正済みの係数を返す.

        Returns
        -------
        C_af : ndarray, shape (n,)
            自家蛍光の強度 (推定AFスペクトルの合計値).
        C_stain_corrected : ndarray, shape (n,)
            漏れ込み補正済みの色素強度.
        """
        c_af, c_stain, _ = self._unmix_vae(X)
        c_stain_corrected = c_stain - self.slope * c_af - self.bg
        return c_af, c_stain_corrected

    def remove_stain_component(self, X, scatter_val=None):
        """色素成分を除去した純粋な自家蛍光スペクトルを返す.

        VAEと最適化によって正しく推定された c_stain を使い、
        元のスペクトルから色素成分を引き算する。これによりノイズ特性を維持しつつ、
        高精度な非線形アンミキシングを実現する。
        """
        _, c_stain, _ = self._unmix_vae(X)
        af_subtracted = X - c_stain[:, None] * self.S_Stain[None, :]
        return np.maximum(af_subtracted, 0)

    def get_raw_coefficients(self, X, scatter_val=None):
        """補正前の生の係数 [c_af, c_stain] を返す."""
        c_af, c_stain, _ = self._unmix_vae(X)
        return np.column_stack([c_af, c_stain])
