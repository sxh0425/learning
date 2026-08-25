"""根据配置创建模型。"""

from my_deeplearning.models.mlp import MLPBinaryClassifier
from my_deeplearning.models.sequence import LSTMBinaryClassifier, RNNBinaryClassifier
from my_deeplearning.models.transformer import AttentionBinaryClassifier, TransformerBinaryClassifier
from my_deeplearning.utils.config import require_keys


def build_model(model_cfg):
    """根据 model_cfg 创建模型。"""
    require_keys(model_cfg, ["type"], "model_cfg")
    model_type = model_cfg["type"]

    if model_type == "mlp_binary":
        require_keys(model_cfg, ["input_dim", "hidden_dim"], "model_cfg")
        return MLPBinaryClassifier(
            input_dim=model_cfg["input_dim"],
            hidden_dim=model_cfg["hidden_dim"],
        )

    if model_type == "rnn_binary":
        require_keys(model_cfg, ["input_size", "hidden_size"], "model_cfg")
        return RNNBinaryClassifier(
            input_size=model_cfg["input_size"],
            hidden_size=model_cfg["hidden_size"],
        )

    if model_type == "lstm_binary":
        require_keys(model_cfg, ["input_size", "hidden_size"], "model_cfg")
        return LSTMBinaryClassifier(
            input_size=model_cfg["input_size"],
            hidden_size=model_cfg["hidden_size"],
        )

    if model_type == "attention_binary":
        require_keys(model_cfg, ["embed_dim", "num_heads"], "model_cfg")
        return AttentionBinaryClassifier(
            embed_dim=model_cfg["embed_dim"],
            num_heads=model_cfg["num_heads"],
        )

    if model_type == "transformer_binary":
        require_keys(model_cfg, ["d_model", "nhead", "dim_feedforward", "num_layers"], "model_cfg")
        return TransformerBinaryClassifier(
            d_model=model_cfg["d_model"],
            nhead=model_cfg["nhead"],
            dim_feedforward=model_cfg["dim_feedforward"],
            num_layers=model_cfg["num_layers"],
        )

    raise ValueError(f"不支持的模型类型: {model_type}")

