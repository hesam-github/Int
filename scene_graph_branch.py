"""
Lightweight star-graph residual for target pedestrian + closest TL/CW.
Not a full STGCN. One message-passing step per frame, then LSTM.
Interactive: can be disabled.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense, Concatenate, Input

def build_scene_graph_branch(tl_node, cw_node, units=64, name='sg_branch'):
    """
    tl_node, cw_node: (B, T, D)  D=9 for tl, 5 for cw
    Returns residual sequence (B, T, units)
    """
    # simple presence-aware message: concat + small dense
    combined = Concatenate(name=f'{name}_cat')([tl_node, cw_node])
    # one-step "message": linear transform
    msg = Dense(units, activation='tanh', name=f'{name}_msg')(combined)
    # temporal aggregation
    out = LSTM(units, return_sequences=True, name=f'{name}_lstm')(msg)
    return out

def interactive_use_graph():
    raw = input("[scene_graph] add lightweight TL+CW graph residual? [y/n, default n]: ").strip().lower()
    return raw == 'y'