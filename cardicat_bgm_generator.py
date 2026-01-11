"""
CardiCat VAE + BGM 合成データ生成モジュール

Author: Based on Patricia A. Apellániz's VAE-BGM implementation
Adapted for CardiCat (TensorFlow/Keras)
"""

import numpy as np
import tensorflow as tf
from sklearn.mixture import BayesianGaussianMixture

from postprocessing import get_pred


class CardiCatBGMGenerator:
    """
    BGMを使用してCardiCat VAEから合成データを生成
    
    既存のVAE潜在空間にBayesian Gaussian Mixtureをフィッティングし、
    学習された分布から新しいサンプルを生成します。
    
    Attributes:
        encoder: 学習済みEncoder (tf.keras.Model)
        decoder: 学習済みDecoder (tf.keras.Model)
        sampling: Sampling layer (mean, log_var -> z)
        latent_dim: 潜在空間の次元数
        bgm: 学習済みBayesianGaussianMixture
        bgm_info: BGM学習時のメタデータ
    """
    
    def __init__(
        self,
        encoder,
        decoder,
        sampling_model,
        latent_dim,
        data_encoder,
        param_dict,
        label_encoder
    ):
        """
        Args:
            encoder: 学習済みEncoder model
            decoder: 学習済みDecoder model
            sampling_model: Sampling layer (final in train_high_vae)
            latent_dim: 潜在空間の次元数
            data_encoder: preprocessing.data_encoder インスタンス
            param_dict: 学習時のパラメータ辞書
            label_encoder: ラベルエンコーダー辞書
        """
        self.encoder = encoder
        self.decoder = decoder
        self.sampling = sampling_model
        self.latent_dim = latent_dim
        self.data_encoder = data_encoder
        self.param_dict = param_dict
        self.label_encoder = label_encoder
        
        self.bgm = None
        self.bgm_info = {}
    
    def fit_bgm(self, train_dataset, n_components=None, max_iter=5000, verbose=True):
        """
        訓練データの潜在空間にBGMをフィッティング
        
        Args:
            train_dataset: tf.data.Dataset形式の訓練データ
            n_components: BGMのコンポーネント数 (デフォルト: latent_dim)
            max_iter: BGMの最大イテレーション数
            verbose: 進捗表示
            
        Returns:
            bool: BGMが収束したかどうか
        """
        if verbose:
            print("[BGM] Extracting latent representations from training data...")
        
        # 1. 訓練データからEncoder経由で潜在パラメータを取得
        all_means = []
        all_log_vars = []
        
        for batch in train_dataset:
            if self.param_dict.get('is_target'):
                batch = batch[0]
            mean, log_var = self.encoder(batch, training=False)
            all_means.append(mean.numpy())
            all_log_vars.append(log_var.numpy())
        
        means = np.vstack(all_means)
        log_vars = np.vstack(all_log_vars)
        
        if verbose:
            print(f"[BGM] Extracted {means.shape[0]} samples with latent dim={means.shape[1]}")
        
        # 2. BGMを潜在空間の平均にフィッティング
        n_comp = n_components or self.latent_dim
        converged = False
        n_try = 0
        max_try = 100
        
        if verbose:
            print(f"[BGM] Fitting BGM with {n_comp} components...")
        
        while not converged and n_try < max_try:
            n_try += 1
            bgm = BayesianGaussianMixture(
                n_components=n_comp,
                random_state=42 + n_try,
                reg_covar=1e-5,
                n_init=10,
                max_iter=max_iter
            ).fit(means)
            
            converged = bgm.converged_
        
        if not converged:
            print(f'[WARNING] BGM did not converge after {n_try} attempts')
        else:
            if verbose:
                print(f"[BGM] Converged after {n_try} attempt(s)")
        
        self.bgm = bgm
        self.bgm_info = {
            'log_var_mean': np.mean(log_vars, axis=0),
            'converged': converged,
            'n_samples_trained': means.shape[0],
            'n_components': n_comp
        }
        
        return converged
    
    def generate_latents(self, n_samples):
        """
        BGMから潜在空間をサンプリング
        
        Args:
            n_samples: 生成するサンプル数
            
        Returns:
            tf.Tensor: サンプリングされた潜在ベクトル (n_samples, latent_dim)
        """
        if self.bgm is None:
            raise RuntimeError("BGM is not trained. Call fit_bgm() first.")
        
        # BGMから平均をサンプリング
        mu_sample = self.bgm.sample(n_samples)[0].astype(np.float32)
        
        # log_varは訓練データの平均値を使用
        log_var_sample = np.tile(
            self.bgm_info['log_var_mean'], (n_samples, 1)
        ).astype(np.float32)
        
        # Reparameterization trick
        z = self.sampling([
            tf.constant(mu_sample),
            tf.constant(log_var_sample)
        ])
        
        return z
    
    def generate(self, n_samples, return_latents=False):
        """
        合成データをDataFrame形式で生成
        
        Args:
            n_samples: 生成するサンプル数
            return_latents: 潜在ベクトルも返すかどうか
            
        Returns:
            pd.DataFrame: 生成された合成データ
            (optional) np.ndarray: 潜在ベクトル
        """
        if self.bgm is None:
            raise RuntimeError("BGM is not trained. Call fit_bgm() first.")
        
        z = self.generate_latents(n_samples)
        
        # 既存のpostprocessing.get_predを活用してデコード
        gen_df, emb_weights = get_pred(
            enc=self.encoder,
            dec=self.decoder,
            latents=z,
            param_dict=self.param_dict,
            oh_tokens=list(self.data_encoder.ohCols.values()),
            emb_sizes=list(self.data_encoder.embCols.values()),
            embCols=list(self.data_encoder.embCols.keys()),
            numFeatures=self.data_encoder.numFeatures,
            catCols=self.data_encoder.catCols,
            numCols=self.data_encoder.numCols,
            numLookup=self.data_encoder.numLookup,
            intCols=self.data_encoder.intCols,
            all_inputs=self.data_encoder.all_inputs,
            col_tokens_all=list(self.data_encoder.col_tokens_all.values()),
            label_encoder=self.label_encoder,
        )
        
        if return_latents:
            return gen_df, z.numpy()
        return gen_df
    
    def generate_gaussian(self, n_samples, return_latents=False):
        """
        標準正規分布から潜在空間をサンプリングして生成（比較用）
        
        Args:
            n_samples: 生成するサンプル数
            return_latents: 潜在ベクトルも返すかどうか
            
        Returns:
            pd.DataFrame: 生成された合成データ
        """
        # 標準正規分布からサンプリング
        mu_sample = np.zeros((n_samples, self.latent_dim), dtype=np.float32)
        log_var_sample = np.zeros((n_samples, self.latent_dim), dtype=np.float32)
        
        z = self.sampling([
            tf.constant(mu_sample),
            tf.constant(log_var_sample)
        ])
        
        gen_df, _ = get_pred(
            enc=self.encoder,
            dec=self.decoder,
            latents=z,
            param_dict=self.param_dict,
            oh_tokens=list(self.data_encoder.ohCols.values()),
            emb_sizes=list(self.data_encoder.embCols.values()),
            embCols=list(self.data_encoder.embCols.keys()),
            numFeatures=self.data_encoder.numFeatures,
            catCols=self.data_encoder.catCols,
            numCols=self.data_encoder.numCols,
            numLookup=self.data_encoder.numLookup,
            intCols=self.data_encoder.intCols,
            all_inputs=self.data_encoder.all_inputs,
            col_tokens_all=list(self.data_encoder.col_tokens_all.values()),
            label_encoder=self.label_encoder,
        )
        
        if return_latents:
            return gen_df, z.numpy()
        return gen_df
    
    def save_bgm(self, path):
        """BGMモデルを保存"""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                'bgm': self.bgm,
                'bgm_info': self.bgm_info,
                'latent_dim': self.latent_dim
            }, f)
        print(f"[BGM] Saved to {path}")
    
    def load_bgm(self, path):
        """BGMモデルを読み込み"""
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.bgm = data['bgm']
        self.bgm_info = data['bgm_info']
        print(f"[BGM] Loaded from {path}")
