"""One star-graph step: pedestrian bbox is the center, scene nodes are neighbors.

This is not Scene-STGCN. There is no class-indexed adjacency and no temporal
graph convolution. One gated message from each neighbor into the center,
then the caller runs its own temporal encoder.
"""
import tensorflow as tf
from keras.layers import Dense, Layer


class StarGraphStep(Layer):
    """nodes[0] is the center (B, T, D0). nodes[1:] are neighbors (B, T, Di)."""

    def __init__(self, units, n_nodes, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.n_nodes = int(n_nodes)
        self.projections = [
            Dense(self.units, activation='tanh', name='node_proj_%d' % i)
            for i in range(self.n_nodes)
        ]
        self.edges = [
            Dense(1, activation='sigmoid', name='edge_%d' % i)
            for i in range(max(self.n_nodes - 1, 0))
        ]
        self.msg = Dense(self.units, name='msg')

    def call(self, nodes):
        if not isinstance(nodes, (list, tuple)) or len(nodes) != self.n_nodes:
            raise ValueError(
                'StarGraphStep expected %d tensors, got %s'
                % (self.n_nodes, type(nodes).__name__))
        hidden = [proj(node) for proj, node in zip(self.projections, nodes)]
        updated = hidden[0]
        for index, other in enumerate(hidden[1:]):
            weight = self.edges[index](tf.concat([updated, other], axis=-1))
            updated = updated + weight * self.msg(other)
        return updated

    def get_config(self):
        config = super().get_config()
        config.update(units=self.units, n_nodes=self.n_nodes)
        return config