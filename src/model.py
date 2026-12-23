from keras import layers, models

def _norm_layer(norm, groups):
    if norm == "batch":
        return layers.BatchNormalization()
    if norm == "group":
        return layers.GroupNormalization(groups=groups)
    raise ValueError(f"Unsupported norm '{norm}'. Expected 'batch' or 'group'.")

def create_vgg_cnn(input_shape=(32, 32, 3), num_classes=10, norm="batch", groups=8):
    model = models.Sequential()
    model.add(layers.Input(shape=input_shape))
    
    # Block 1
    model.add(layers.Conv2D(32, (3,3), padding='same', activation='relu'))
    model.add(_norm_layer(norm, groups))
    model.add(layers.Conv2D(32, (3,3), padding='same', activation='relu'))
    model.add(_norm_layer(norm, groups))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(0.2))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding='same', activation='relu'))
    model.add(_norm_layer(norm, groups))
    model.add(layers.Conv2D(64, (3, 3), padding='same', activation='relu'))
    model.add(_norm_layer(norm, groups))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.3))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), padding='same', activation='relu'))
    model.add(_norm_layer(norm, groups))
    model.add(layers.Conv2D(128, (3, 3), padding='same', activation='relu'))
    model.add(_norm_layer(norm, groups))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.4))

    # Dense Classifier Head
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu')) 
    model.add(_norm_layer(norm, groups))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation='softmax'))
    return model

if  __name__ == "__main__":
    model = create_vgg_cnn()
    model.summary()