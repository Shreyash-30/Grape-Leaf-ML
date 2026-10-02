import tensorflow as tf

def build_model(config, model_name="mobilenetv2"):
    input_shape = (*config.IMG_SIZE, 3)
    
    if model_name == "mobilenetv2":
        base_model = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
        preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
    elif model_name == "resnet50v2":
        base_model = tf.keras.applications.ResNet50V2(input_shape=input_shape, include_top=False, weights='imagenet')
        preprocess_fn = tf.keras.applications.resnet_v2.preprocess_input
    else:
        raise ValueError("Unknown model")
        
    base_model.trainable = False
    
    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(config.NUM_CLASSES, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs, name=f"{model_name}_baseline")
    
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_params = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    total_params = trainable_params + non_trainable_params
    
    metadata = {
        "model_name": model.name,
        "input_size": config.IMG_SIZE,
        "pretrained": "imagenet",
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "non_trainable_parameters": int(non_trainable_params)
    }
    
    return model, preprocess_fn, metadata, base_model
