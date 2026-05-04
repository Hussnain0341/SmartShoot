"""

Generate human parsing maps/segmentation in CIHP_PGN format for any images, without labels/edges.

"""

from __future__ import print_function
import sys
import os

# Add the ImgParse directory to the Python path so utils can be found
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from utils import *
from utils.utils import IMG_MEAN  # Explicitly import IMG_MEAN
from PIL import Image
import numpy as np
import tensorflow as tf

# Configure TensorFlow
tf.compat.v1.disable_eager_execution()
tf.compat.v1.disable_v2_behavior()
config = tf.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True

import argparse
from datetime import datetime
import time
import scipy.misc
import scipy.io as sio
import cv2
from glob import glob

# set number of available GPUs, leave blank for CPU, otherwise 0/0,1/0,1,2/0,1,2,3
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


N_CLASSES = 20    # Total number of CIHP class labels including background
DATA_DIR = './datasets/CIHP'    # dataset folder

# Path to the single test image
TEST_IMAGE_PATH = './test.jpg'

# Get number to images in the folder
image_dir = None
if os.path.exists(os.path.join(DATA_DIR, "image/")):    # see if there's a folder named "inside" the directory
    image_dir = os.path.join(DATA_DIR, "image/")
else:
    image_dir = DATA_DIR    # otherwise take the data directory as the image folder

# For single image testing
NUM_IMAGES = 1

RESTORE_FROM = os.path.join(current_dir, 'checkpoint')  # Use absolute path to checkpoint


def process_human_parse(input_image_path):
    """
    Process a human image using PGN model and save the parsing results.
    
    Args:
        input_image_path: Path to the input human image
        
    Returns:
        parsing_vis_path: Path to the visualization output image
    """
    # Create output directories with the new paths
    parsing_dir = os.path.join('D:\\FYP\\GmmTom\\data\\test\\image-parse-new')
    if not os.path.exists(parsing_dir):
        os.makedirs(parsing_dir)
    parsing_vis_dir = os.path.join('D:\\FYP\\GmmTom\\data\\test\\image-parse')
    if not os.path.exists(parsing_vis_dir):
        os.makedirs(parsing_vis_dir)
    
    # Load the test image
    test_image = cv2.imread(input_image_path)
    if test_image is None:
        print(f"Error: Could not load image from {input_image_path}")
        return None
    
    # Convert BGR to RGB (TensorFlow uses RGB)
    test_image = test_image[:, :, ::-1]
    
    # Create a new graph for this operation
    graph = tf.compat.v1.Graph()
    with graph.as_default():
        # Create a placeholder for the input image
        input_image = tf.compat.v1.placeholder(tf.float32, shape=[None, None, 3])
        
        # Normalize the image (subtract mean)
        processed_image = input_image - IMG_MEAN
    
        # Add batch dimension
        image_batch = tf.expand_dims(processed_image, 0)
        
        # Create a reversed version of the image for ensemble prediction
        image_rev = tf.reverse(processed_image, tf.stack([1]))
        image_rev = tf.expand_dims(image_rev, 0)
    
        # Combine original and reversed image
        image_batch = tf.concat([image_batch, image_rev], 0)
        
        h_orig, w_orig = tf.cast(tf.shape(image_batch)[1], dtype=tf.float32), tf.cast(tf.shape(image_batch)[2], dtype=tf.float32)
        image_batch050 = tf.image.resize(image_batch, tf.stack(
            [tf.cast(tf.multiply(h_orig, 0.50), dtype=tf.int32), tf.cast(tf.multiply(w_orig, 0.50), dtype=tf.int32)]))
        image_batch075 = tf.image.resize(image_batch, tf.stack(
            [tf.cast(tf.multiply(h_orig, 0.75), dtype=tf.int32), tf.cast(tf.multiply(w_orig, 0.75), dtype=tf.int32)]))
        image_batch125 = tf.image.resize(image_batch, tf.stack(
            [tf.cast(tf.multiply(h_orig, 1.25), dtype=tf.int32), tf.cast(tf.multiply(w_orig, 1.25), dtype=tf.int32)]))
        image_batch150 = tf.image.resize(image_batch, tf.stack(
            [tf.cast(tf.multiply(h_orig, 1.50), dtype=tf.int32), tf.cast(tf.multiply(w_orig, 1.50), dtype=tf.int32)]))
        image_batch175 = tf.image.resize(image_batch, tf.stack(
            [tf.cast(tf.multiply(h_orig, 1.75), dtype=tf.int32), tf.cast(tf.multiply(w_orig, 1.75), dtype=tf.int32)]))

        # Create network.
        with tf.compat.v1.variable_scope('', reuse=False):
            net_100 = PGNModel({'data': image_batch},
                               is_training=False, n_classes=N_CLASSES)
        with tf.compat.v1.variable_scope('', reuse=True):
            net_050 = PGNModel({'data': image_batch050},
                               is_training=False, n_classes=N_CLASSES)
        with tf.compat.v1.variable_scope('', reuse=True):
            net_075 = PGNModel({'data': image_batch075},
                               is_training=False, n_classes=N_CLASSES)
        with tf.compat.v1.variable_scope('', reuse=True):
            net_125 = PGNModel({'data': image_batch125},
                               is_training=False, n_classes=N_CLASSES)
        with tf.compat.v1.variable_scope('', reuse=True):
            net_150 = PGNModel({'data': image_batch150},
                               is_training=False, n_classes=N_CLASSES)
        with tf.compat.v1.variable_scope('', reuse=True):
            net_175 = PGNModel({'data': image_batch175},
                               is_training=False, n_classes=N_CLASSES)

        # parsing net
        parsing_out1_050 = net_050.layers['parsing_fc']
        parsing_out1_075 = net_075.layers['parsing_fc']
        parsing_out1_100 = net_100.layers['parsing_fc']
        parsing_out1_125 = net_125.layers['parsing_fc']
        parsing_out1_150 = net_150.layers['parsing_fc']
        parsing_out1_175 = net_175.layers['parsing_fc']

        parsing_out2_050 = net_050.layers['parsing_rf_fc']
        parsing_out2_075 = net_075.layers['parsing_rf_fc']
        parsing_out2_100 = net_100.layers['parsing_rf_fc']
        parsing_out2_125 = net_125.layers['parsing_rf_fc']
        parsing_out2_150 = net_150.layers['parsing_rf_fc']
        parsing_out2_175 = net_175.layers['parsing_rf_fc']

        # edge net
        edge_out2_100 = net_100.layers['edge_rf_fc']

        # Get the shape of parsing_out1_100 as the reference shape
        reference_shape = tf.shape(parsing_out1_100)
        
        # combine resize - ensure all tensors have the same shape
        parsing_out1 = tf.reduce_mean(tf.stack([
            tf.image.resize(parsing_out1_050, reference_shape[1:3]),
            tf.image.resize(parsing_out1_075, reference_shape[1:3]),
            parsing_out1_100,
            tf.image.resize(parsing_out1_125, reference_shape[1:3]),
            tf.image.resize(parsing_out1_150, reference_shape[1:3]),
            tf.image.resize(parsing_out1_175, reference_shape[1:3])
        ]), axis=0)

        # Get the shape of parsing_out2_100 as the reference shape
        reference_shape2 = tf.shape(parsing_out2_100)
        
        # combine resize - ensure all tensors have the same shape
        parsing_out2 = tf.reduce_mean(tf.stack([
            tf.image.resize(parsing_out2_050, reference_shape2[1:3]),
            tf.image.resize(parsing_out2_075, reference_shape2[1:3]),
            parsing_out2_100,
            tf.image.resize(parsing_out2_125, reference_shape2[1:3]),
            tf.image.resize(parsing_out2_150, reference_shape2[1:3]),
            tf.image.resize(parsing_out2_175, reference_shape2[1:3])
        ]), axis=0)

        raw_output = tf.reduce_mean(tf.stack([parsing_out1, parsing_out2]), axis=0)
        head_output, tail_output = tf.unstack(raw_output, num=2, axis=0)
        tail_list = tf.unstack(tail_output, num=20, axis=2)
        tail_list_rev = [None] * 20

        # for xx in xrange(14):
        for xx in range(14):
            tail_list_rev[xx] = tail_list[xx]
        tail_list_rev[14] = tail_list[15]
        tail_list_rev[15] = tail_list[14]
        tail_list_rev[16] = tail_list[17]
        tail_list_rev[17] = tail_list[16]
        tail_list_rev[18] = tail_list[19]
        tail_list_rev[19] = tail_list[18]
        tail_output_rev = tf.stack(tail_list_rev, axis=2)
        tail_output_rev = tf.reverse(tail_output_rev, tf.stack([1]))

        raw_output_all = tf.reduce_mean(
            tf.stack([head_output, tail_output_rev]), axis=0)
        raw_output_all = tf.expand_dims(raw_output_all, axis=0)
        pred_scores = tf.reduce_max(raw_output_all, axis=3)
        raw_output_all = tf.argmax(raw_output_all, axis=3)
        pred_all = tf.expand_dims(raw_output_all, axis=3)  # Create 4-d tensor.

        # Which variables to load.
        restore_var = tf.compat.v1.global_variables()
        # Set up tf session and initialize variables.
        config = tf.compat.v1.ConfigProto()
        config.gpu_options.allow_growth = True
        sess = tf.compat.v1.Session(config=config)
        init = tf.compat.v1.global_variables_initializer()

        sess.run(init)
        sess.run(tf.compat.v1.local_variables_initializer())

        # Load weights.
        loader = tf.compat.v1.train.Saver(var_list=restore_var)
        if RESTORE_FROM is not None:
            if load(loader, sess, RESTORE_FROM):
                print(" [*] Load SUCCESS")
            else:
                print(" [!] Load failed...")
                return None

        # Get the filename without extension for saving
        img_id = os.path.splitext(os.path.basename(input_image_path))[0]
    
        # Run the model
        parsing_, scores = sess.run([pred_all, pred_scores], 
                                   feed_dict={input_image: test_image})
    
        # Save the results
        print(f"Saving PGN parsing results for {img_id}...")
        
        # Save visualization
        msk = decode_labels(parsing_, num_classes=N_CLASSES)
        parsing_im = Image.fromarray(msk[0])
        parsing_vis_path = '{}/{}.png'.format(parsing_vis_dir, img_id)
        parsing_im.save(parsing_vis_path)
        
        # Save parsing map
        parsing_map_path = '{}/{}.png'.format(parsing_dir, img_id)
        cv2.imwrite(parsing_map_path, parsing_[0, :, :, 0])
        
        # Close the session
        sess.close()
        print("PGN parsing completed successfully!")
    
    return parsing_vis_path


def main():
    """Create the model and start the evaluation process."""
    # Call the process_human_parse function with the test image
    process_human_parse(TEST_IMAGE_PATH)


if __name__ == '__main__':
    main()
