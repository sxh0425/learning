"""配置检查工具。"""


def require_keys(mapping, keys, section_name):
    """检查字典里是否包含必须字段。"""
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise KeyError(f"{section_name} 缺少必要字段: {missing}")

