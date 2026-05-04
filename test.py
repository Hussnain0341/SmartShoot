# import tensorflow as tf

# gpus = tf.config.list_physical_devices('GPU')
# if gpus:
#     try:
#         for gpu in gpus:
#             tf.config.experimental.set_memory_growth(gpu, True)
#         print("[INFO] TensorFlow GPU memory growth enabled.")
#     except RuntimeError as e:
#         print("Runtime error:", e)

# from human_mask import process_human_image

# process_human_image('M1.jpg')

import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")