
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers
from keras.src.backend.common.variables import Variable


# Fix Keras and NumPy 1.26 compatibility
def compatible_array(self, dtype=None, copy=None):
    array = self.numpy()

    if copy is None:
        return np.asarray(array, dtype=dtype)

    return np.array(array, dtype=dtype, copy=copy)


Variable.__array__ = compatible_array


# Prevent automatic masking conflicts
@keras.utils.register_keras_serializable()
class RemoveMask(layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True

    def call(self, inputs):
        return tf.identity(inputs)

    def compute_mask(self, inputs, mask=None):
        return None


def build_model(source_vocab, target_vocab, units=128):

    # Model inputs
    source = keras.Input(
        shape=(None,), dtype='int32', name='source'
    )

    target = keras.Input(
        shape=(None,), dtype='int32', name='target'
    )

    # Ignore padding tokens
    source_mask = layers.Lambda(
        lambda x: tf.not_equal(x, 0),
        output_shape=(None,)
    )(source)

    target_mask = layers.Lambda(
        lambda x: tf.not_equal(x, 0),
        output_shape=(None,)
    )(target)

    # Encoder
    embedded = layers.Embedding(source_vocab, 64)(source)

    encoded, state = layers.GRU(
        units,
        return_sequences=True,
        return_state=True
    )(embedded, mask=source_mask)

    # Decoder
    decoder_embedding = layers.Embedding(
        target_vocab, 64
    )(target)

    decoded = layers.GRU(
        units,
        return_sequences=True
    )(
        decoder_embedding,
        initial_state=state,
        mask=target_mask
    )

    # Additive attention
    context, scores = layers.AdditiveAttention(
        name='attention'
    )(
        [decoded, encoded],
        mask=[target_mask, source_mask],
        return_attention_scores=True
    )

    # Translation output
    combined = layers.Concatenate()([decoded, context])

    logits = layers.Dense(
        target_vocab,
        name='translation'
    )(combined)

    # Remove automatic output masking
    logits = RemoveMask(name='remove_output_mask')(logits)

    return keras.Model([source, target], [logits, scores])


def masked_loss(y_true, logits):

    loss = keras.losses.sparse_categorical_crossentropy(
        y_true,
        logits,
        from_logits=True
    )

    mask = tf.cast(tf.not_equal(y_true, 0), loss.dtype)

    return tf.math.divide_no_nan(
        tf.reduce_sum(loss * mask),
        tf.reduce_sum(mask)
    )


def masked_accuracy(y_true, logits):

    y_true = tf.cast(y_true, tf.int64)

    mask = tf.cast(
        tf.not_equal(y_true, 0),
        tf.float32
    )

    correct = tf.cast(
        tf.equal(y_true, tf.argmax(logits, axis=-1)),
        tf.float32
    )

    return tf.math.divide_no_nan(
        tf.reduce_sum(correct * mask),
        tf.reduce_sum(mask)
    )
