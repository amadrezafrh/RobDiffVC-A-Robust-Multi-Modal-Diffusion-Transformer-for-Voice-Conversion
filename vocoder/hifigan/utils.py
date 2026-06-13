import torch


def get_padding(k, d):
    return int((k * d - d) / 2)
