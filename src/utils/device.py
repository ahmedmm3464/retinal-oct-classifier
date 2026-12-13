import tensorflow as tf

def configure_device(config):
    hardware = config["hardware"]

    gpus = tf.config.list_physical_devices("GPU")

    use_gpu = (hardware["device"] == "gpu"or (hardware["device"] == "auto" and len(gpus) > 0))

    if use_gpu and gpus:
        for gpu in gpus:
            if hardware["memory_growth"]:
                tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Using GPU: {gpus}")

    elif hardware["device"] == "gpu":
        raise RuntimeError("GPU requested but not available")

    else:
        print("Using CPU")

    if hardware["mixed_precision"]:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")