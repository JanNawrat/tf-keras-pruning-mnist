import keras
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot

BATCH_SIZE = 128
VALIDATION_SPLIT = 0.2
TRAINING_EPOCHS = 8
FINAL_SPARSITY = 0.8
PRUNING_EPOCHS = 2
BONUS_EPOCHS = 1
VALIDATION_SPLIT = 0.2

def prune_model(
        test_model,
        x_train,
        y_train,
        final_sparsity=FINAL_SPARSITY,
        pruning_epochs=PRUNING_EPOCHS,
        bonus_epochs=BONUS_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
    ):
    train_size = x_train.shape[0] * (1. - validation_split)
    end_step = np.ceil(train_size / batch_size).astype(np.int32) * pruning_epochs

    pruning_params = {
        'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
            initial_sparsity=0.0,
            final_sparsity=final_sparsity,
            begin_step=0,
            end_step=end_step,
        )
    }

    pruned_model = tfmot.sparsity.keras.prune_low_magnitude(test_model, **pruning_params)
    pruned_model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    callbacks = [tfmot.sparsity.keras.UpdatePruningStep()]

    pruned_model.fit(
        x_train,
        y_train,
        batch_size=batch_size,
        epochs=pruning_epochs+bonus_epochs,
        validation_split=validation_split,
        callbacks=callbacks,
    )
    return pruned_model

if __name__ == '__main__':
    # loading MNIST dataset
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # classifier model definition
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(28,28,1)),
        tf.keras.layers.Conv2D(32, kernel_size=3, activation='relu'),
        tf.keras.layers.MaxPooling2D(2, strides=2),
        tf.keras.layers.Conv2D(32, kernel_size=3, activation='relu'),
        tf.keras.layers.MaxPooling2D(2, strides=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(100, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10)
    ])

    # model compilation
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

    # model training
    model.fit(
        x_train,
        y_train,
        epochs=TRAINING_EPOCHS,
        validation_split=VALIDATION_SPLIT,
        batch_size=BATCH_SIZE
    )

    # saving the baseline model
    tf.keras.models.save_model(model, 'baseline.keras')

    # model pruning
    pruned_model = prune_model(
        tf.keras.models.load_model('baseline.keras'),
        x_train,
        y_train,
    )

    # saving the pruned model
    tf.keras.models.save_model(pruned_model, 'pruned.keras')

    # performance comparison
    _, baseline_accuracy = model.evaluate(x_test, y_test, verbose=0)
    _, pruned_accuracy = pruned_model.evaluate(x_test, y_test, verbose=0)
    print(f'Baseline model accuracy:\t{baseline_accuracy}')
    print(f'Pruned model accuracy:\t{pruned_accuracy}')