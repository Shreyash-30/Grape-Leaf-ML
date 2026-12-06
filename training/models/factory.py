import tensorflow as tf

def swin_preprocess(image):
    # Scale to [0, 1] and normalize with ImageNet mean/std expected by Swin
    image = image / 255.0
    mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
    std = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)
    return (image - mean) / std

class SwinClassifier(tf.keras.Model):
    def __init__(self, num_classes, dense_units, dropout_rate, name):
        super().__init__(name=name)
        from transformers import TFSwinModel
        self.base_model = TFSwinModel.from_pretrained("microsoft/swin-tiny-patch4-window7-224", use_safetensors=False)
        self.base_model.trainable = False
        self.dense1 = tf.keras.layers.Dense(dense_units, activation='relu')
        self.drop = tf.keras.layers.Dropout(dropout_rate)
        self.out = tf.keras.layers.Dense(num_classes, activation='softmax')

    def call(self, inputs, training=False):
        # Swin expects NCHW (batch, channel, height, width) for TF pixel_values eagerly
        x = tf.transpose(inputs, perm=[0, 3, 1, 2])
        # Enforce static spatial dimensions explicitly to ensure HuggingFace shape_list returns ints
        # This prevents OperatorNotAllowedInGraphError when HF traces the model graph
        x.set_shape([None, 3, 224, 224])
        x = self.base_model(pixel_values=x, training=False).pooler_output
        x = self.dense1(x)
        x = self.drop(x, training=training)
        return self.out(x)

class SpatialCrossAttention(tf.keras.layers.Layer):
    def __init__(self, num_positions, width=128, **kwargs):
        super().__init__(**kwargs)
        self.num_positions = num_positions
        self.tokens = tf.keras.layers.Reshape((num_positions, -1))
        self.project = tf.keras.layers.Dense(width)
        self.position = tf.keras.layers.Embedding(num_positions, width)
        self.normalize = tf.keras.layers.LayerNormalization()
        self.attention = tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=width // 4)

    def call(self, query, feature_map, training=False):
        tokens = self.project(self.tokens(feature_map))
        tokens = self.normalize(tokens + self.position(tf.range(self.num_positions)))
        summary = self.attention(query=query, value=tokens, key=tokens, training=training)
        return tf.squeeze(summary, axis=1)


class EfficientNetSwinClassifier(tf.keras.Model):
    def __init__(self, num_classes, fusion_dense_units, dropout_rate, name, fusion="pooled"):
        super().__init__(name=name)
        from transformers import TFSwinModel
        self.swin_base = TFSwinModel.from_pretrained("microsoft/swin-tiny-patch4-window7-224", use_safetensors=False)
        self.swin_base.trainable = False

        self.fusion = fusion
        if fusion not in ("pooled", "multiscale_pool", "cross_attention", "fine_only", "coarse_only"):
            raise ValueError(f"Unknown hybrid fusion: {fusion}")
        self.eff_base = tf.keras.applications.EfficientNetB2(
            include_top=False, weights='imagenet', input_shape=(224, 224, 3)
        )
        if fusion != "pooled":
            fine = self.eff_base.get_layer("block3c_add").output
            coarse = self.eff_base.get_layer("block5d_add").output
            self.eff_base = tf.keras.Model(self.eff_base.input, [fine, coarse], name="efficientnetb2_multiscale")
        self.eff_base.trainable = False

        if fusion in ("pooled", "multiscale_pool"):
            self.eff_pool = tf.keras.layers.GlobalAveragePooling2D()
        if fusion == "multiscale_pool":
            self.fine_projection = tf.keras.layers.Dense(128)
            self.coarse_projection = tf.keras.layers.Dense(128)
        if fusion in ("cross_attention", "fine_only", "coarse_only"):
            self.query = tf.keras.layers.Dense(128)
            if fusion != "coarse_only":
                self.fine_attention = SpatialCrossAttention(28 * 28, name="fine_attention")
            if fusion != "fine_only":
                self.coarse_attention = SpatialCrossAttention(14 * 14, name="coarse_attention")

        self.concat = tf.keras.layers.Concatenate()
        self.fusion_dense = tf.keras.layers.Dense(fusion_dense_units, activation='relu')
        self.drop = tf.keras.layers.Dropout(dropout_rate)
        self.out = tf.keras.layers.Dense(num_classes, activation='softmax')

    def call(self, inputs, training=False):
        # 1. Swin branch
        swin_inputs = swin_preprocess(inputs)
        swin_inputs = tf.transpose(swin_inputs, perm=[0, 3, 1, 2])
        swin_inputs.set_shape([None, 3, 224, 224])
        swin_features = self.swin_base(pixel_values=swin_inputs, training=training and self.swin_base.trainable).pooler_output

        # 2. EfficientNet branch
        eff_inputs = tf.keras.applications.efficientnet.preprocess_input(inputs)
        eff_features = self.eff_base(eff_inputs, training=training and self.eff_base.trainable)
        if self.fusion == "pooled":
            summaries = [self.eff_pool(eff_features)]
        elif self.fusion == "multiscale_pool":
            fine, coarse = eff_features
            summaries = [
                self.fine_projection(self.eff_pool(fine)),
                self.coarse_projection(self.eff_pool(coarse)),
            ]
        else:
            fine, coarse = eff_features
            query = self.query(swin_features)[:, tf.newaxis, :]
            summaries = []
            if self.fusion != "coarse_only":
                summaries.append(self.fine_attention(query, fine, training=training))
            if self.fusion != "fine_only":
                summaries.append(self.coarse_attention(query, coarse, training=training))

        merged = self.concat([*summaries, swin_features])
        x = self.fusion_dense(merged)
        x = self.drop(x, training=training)
        return self.out(x)

def build_model(config, exp_config):
    model_name = exp_config.model_name
    input_shape = (*config.IMG_SIZE, 3)

    if model_name == "mobilenetv2":
        base_model = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
        preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
    elif model_name == "resnet50v2":
        base_model = tf.keras.applications.ResNet50V2(input_shape=input_shape, include_top=False, weights='imagenet')
        preprocess_fn = tf.keras.applications.resnet_v2.preprocess_input

    elif model_name == "efficientnetb2":
        base_model = tf.keras.applications.EfficientNetB2(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        preprocess_fn = tf.keras.applications.efficientnet.preprocess_input

    if model_name in ("mobilenetv2", "resnet50v2", "efficientnetb2"):
        inputs = tf.keras.Input(shape=input_shape)
        if exp_config.trainable_backbone_layers > 0:
            for layer in base_model.layers[:-exp_config.trainable_backbone_layers]:
                layer.trainable = False
            x = base_model(inputs)
        else:
            base_model.trainable = False
            x = base_model(inputs, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dense(exp_config.dense_units, activation='relu')(x)
        x = tf.keras.layers.Dropout(exp_config.dropout)(x)
        outputs = tf.keras.layers.Dense(config.NUM_CLASSES, activation='softmax')(x)
        model = tf.keras.Model(inputs, outputs, name=f"{model_name}_{exp_config.experiment_name}")

    elif model_name == "swintiny":
        model = SwinClassifier(config.NUM_CLASSES, exp_config.dense_units, exp_config.dropout, f"{model_name}_{exp_config.experiment_name}")
        # Build model eagerly to initialize weights
        model(tf.zeros((1, *config.IMG_SIZE, 3)))
        preprocess_fn = swin_preprocess

    elif model_name == "efficientnet_swin":
        model = EfficientNetSwinClassifier(
            num_classes=config.NUM_CLASSES,
            fusion_dense_units=exp_config.fusion_dense_units,
            dropout_rate=exp_config.dropout,
            name=f"{model_name}_{exp_config.experiment_name}",
            fusion=exp_config.hybrid_fusion,
        )
        # Build model eagerly to initialize weights
        model(tf.zeros((1, *config.IMG_SIZE, 3)))
        # Preprocessing is handled inside the model's call method directly on the branches
        preprocess_fn = lambda x: x

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model, preprocess_fn, {
        "total_parameters": int(model.count_params()),
        "trainable_parameters": int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)),
    }
