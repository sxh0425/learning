"""模型配置。

这里平铺放几套常用参数。
你需要哪套，就直接在自己的 main 里引用哪套。
"""

# MLP
mlp_binary = {
    "type": "mlp_binary",
    "input_dim": 2,
    "hidden_dim": 8,
}

# RNN
rnn_binary = {
    "type": "rnn_binary",
    "input_size": 2,
    "hidden_size": 8,
}

# LSTM
lstm_binary = {
    "type": "lstm_binary",
    "input_size": 2,
    "hidden_size": 8,
}

# Attention
attention_binary = {
    "type": "attention_binary",
    "embed_dim": 8,
    "num_heads": 2,
}

# Transformer
transformer_binary = {
    "type": "transformer_binary",
    "d_model": 8,
    "nhead": 2,
    "dim_feedforward": 16,
    "num_layers": 2,
}

# EEG Transformer
transformer_eeg_binary = {
    "type": "transformer_binary",
    "d_model": 19,
    "nhead": 1,
    "dim_feedforward": 32,
    "num_layers": 1,
}

rnn_eeg_binary = {
    "type": "rnn_binary",
    "input_size": 19,
    "hidden_size": 32,
}