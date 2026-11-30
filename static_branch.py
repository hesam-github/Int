"""Per-track constant features (age, gender, ...) as ONE small gated branch, not one LSTM each."""

import tensorflow as tf
from keras.layers import Add, Concatenate, Dense, Dropout, Multiply

# every '<key>_node' written by pie_attributes.attach_attributes is constant along a track
STATIC_KEYS = ('age_node', 'gender_node', 'intersection_node', 'designated_node',
               'signalized_node', 'traffic_direction_node', 'num_lanes_node',
               'group_size_node', 'motion_direction_node', 'static_attrs')


class StaticFirstStep(tf.keras.layers.Layer):
    """(B, T, D) -> (B, sum of range widths): first time step of the given column ranges."""

    def __init__(self, ranges, **kwargs):
        super().__init__(**kwargs)
        self.ranges = tuple((int(a), int(b)) for a, b in ranges)

    def call(self, x):
        return tf.concat([x[:, 0, a:b] for a, b in self.ranges], axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update(ranges=[list(r) for r in self.ranges])
        return config


def add_static_gated(dec_in, core, residual, ranges, units,
                     kernel_regularizer=None, group_drop=0.3, name='static'):
    """Returns (new residual, static vector, gate). Same gate rule as the other gated_add branches.
    group_drop zeroes the WHOLE static input vector for a random fraction of training samples."""
    x = StaticFirstStep(ranges, name=f'{name}_first_step')(dec_in)
    if group_drop:
        x = Dropout(group_drop, noise_shape=(None, 1), name=f'{name}_group_drop')(x)
    h = Dense(units, activation='tanh', kernel_regularizer=kernel_regularizer,
              name=f'{name}_dense')(x)
    gate = Dense(1, activation='sigmoid', name=f'gate_{name}')(
        Concatenate(name=f'gate_in_{name}')([core, h]))
    residual = Add(name=f'add_{name}')(
        [residual, Multiply(name=f'gated_{name}')([gate, h])])
    return residual, h, gate


if __name__ == '__main__':
    from keras.layers import Input
    from keras.models import Model
    dec = Input((15, 22))
    core = Input((128,))
    out, h, g = add_static_gated(dec, core, core, [(4, 8), (8, 11)], 128)
    model = Model([dec, core], [out, h, g])
    n = model.count_params()
    print('static branch params:', n)
    print('PASS' if n == 1281 else 'FAIL')