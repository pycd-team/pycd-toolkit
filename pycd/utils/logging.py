# pycd/utils/logging.py

import logging

def init_logger(level: int = logging.INFO, log_file: str = None):
    """
    初始化全局日志：
      - level: 日志级别，默认为 INFO
      - log_file: 如果不为 None，则把日志同时写入该文件
    """
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers
    )
