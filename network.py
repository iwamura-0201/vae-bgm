#########################
#### CardiCat ###########
#########################


import tensorflow as tf
from tensorflow.keras import layers

from src.utils import flatten_list


def encoder(all_inputs, all_features, latent_dim, hidden_dim=256, n_layers=4, dropout_rate=0.0):
    """Returns the VAE encoder architecture

    Args:
        all_inputs (List[KerasTensor]): A list of KerasTensors of inputs
        all_features (KerasTensor): A concatination of all input features
        latent_dim (int): the dimension of the latent model
        hidden_dim (int): the width of hidden layers
        n_layers (int): the number of hidden layers
        dropout_rate (float): dropout rate
    """
    x = all_features
    for i in range(n_layers):
        x = layers.Dense(hidden_dim, activation="relu", name=f"enc_h{i}")(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate)(x)
            
    mean = layers.Dense(latent_dim, name="mean", activation="linear")(x)
    log_var = layers.Dense(latent_dim, name="log_var", activation="linear")(x)
    enc_model = tf.keras.Model(all_inputs, (mean, log_var), name="Encoder")
    return enc_model


def decoder(all_inputs, all_features, layer_sizes, hidden_dim=256, n_layers=4, dropout_rate=0.0):
    """Returns the VAE decoder architecture

    Args:
        all_inputs (List[KerasTensor]): A list of KerasTensors of inputs
        all_features (KerasTensor): A concatination of all input features
        layer_sizes (list): A list of the layer sizes for the output
        hidden_dim (int): the width of hidden layers
        n_layers (int): the number of hidden layers
        dropout_rate (float): dropout rate
    """
    x = all_features
    for i in range(n_layers):
        x = layers.Dense(hidden_dim, activation="relu", name=f"dec_h{i}")(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate)(x)

    output = layers.Dense(sum(flatten_list(layer_sizes)), activation="linear")(x)
    dec_model = tf.keras.Model(all_inputs, output, name="Decoder")
    return dec_model
