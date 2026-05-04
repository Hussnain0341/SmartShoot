import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import time
from tensorboardX import SummaryWriter
import argparse
import sys

# Add GmmTom directory to path to import modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'GmmTom'))

from GmmTom.cp_dataset import CPDataset, CPDataLoader
from GmmTom.networks import GMM, UnetGenerator, load_checkpoint
from GmmTom.visualization import board_add_image, board_add_images, save_images

def get_gmm_opt():
    """Create options for GMM model without parsing command line arguments"""
    opt = argparse.Namespace()
    opt.name = "GMM"
    opt.gpu_ids = ""
    opt.workers = 0  # Always use 0 for CPU-only
    opt.batch_size = 1  # Lowered for memory efficiency
    opt.dataroot = os.path.join('GmmTom', 'data')
    opt.datamode = "test"
    opt.stage = "GMM"
    opt.data_list = "test_pairs.txt"
    opt.fine_width = 192
    opt.fine_height = 256
    opt.radius = 5
    opt.grid_size = 5
    opt.tensorboard_dir = os.path.join('GmmTom', 'tensorboard')
    opt.result_dir = os.path.join('GmmTom', 'result')
    opt.checkpoint = os.path.join('GmmTom', 'checkpoints', 'GMM', 'gmm_final.pth')
    opt.display_count = 1
    opt.shuffle = False
    return opt

def get_tom_opt():
    """Create options for TOM model without parsing command line arguments"""
    opt = argparse.Namespace()
    opt.name = "TOM"
    opt.gpu_ids = ""
    opt.workers = 0  # Always use 0 for CPU-only
    opt.batch_size = 1  # Lowered for memory efficiency
    opt.dataroot = os.path.join('GmmTom', 'data')
    opt.datamode = "test"
    opt.stage = "TOM"
    opt.data_list = "test_pairs.txt"
    opt.fine_width = 192
    opt.fine_height = 256
    opt.radius = 5
    opt.grid_size = 5
    opt.tensorboard_dir = os.path.join('GmmTom', 'tensorboard')
    opt.result_dir = os.path.join('GmmTom', 'result')
    opt.checkpoint = os.path.join('GmmTom', 'checkpoints', 'TOM', 'tom_final.pth')
    opt.display_count = 1
    opt.shuffle = False
    return opt

def test_gmm(opt, test_loader, model, board):
    """Run the GMM model test (CPU only)"""
    model.to('cpu')
    model.eval()
    
    # Define the base directory for GMM outputs
    gmm_base_dir = os.path.join('GmmTom', 'data', 'test')
    
    # Set up output directories for GMM
    warp_cloth_dir = os.path.join(gmm_base_dir, 'warp-cloth')
    if not os.path.exists(warp_cloth_dir):
        os.makedirs(warp_cloth_dir)
    warp_mask_dir = os.path.join(gmm_base_dir, 'warp-mask')
    if not os.path.exists(warp_mask_dir):
        os.makedirs(warp_mask_dir)
    result_dir1 = os.path.join(gmm_base_dir, 'result_dir')
    if not os.path.exists(result_dir1):
        os.makedirs(result_dir1)
    overlayed_TPS_dir = os.path.join(gmm_base_dir, 'overlayed_TPS')
    if not os.path.exists(overlayed_TPS_dir):
        os.makedirs(overlayed_TPS_dir)
    warped_grid_dir = os.path.join(gmm_base_dir, 'warped_grid')
    if not os.path.exists(warped_grid_dir):
        os.makedirs(warped_grid_dir)
    
    for step, inputs in enumerate(test_loader.data_loader):
        iter_start_time = time.time()

        c_names = inputs['c_name']
        im_names = inputs['im_name']
        im = inputs['image'].to('cpu')
        im_pose = inputs['pose_image'].to('cpu')
        im_h = inputs['head'].to('cpu')
        shape = inputs['shape'].to('cpu')
        agnostic = inputs['agnostic'].to('cpu')
        c = inputs['cloth'].to('cpu')
        cm = inputs['cloth_mask'].to('cpu')
        im_c = inputs['parse_cloth'].to('cpu')
        im_g = inputs['grid_image'].to('cpu')
        shape_ori = inputs['shape_ori'].to('cpu')  # original body shape without blurring

        grid, theta = model(agnostic, cm)
        warped_cloth = F.grid_sample(c, grid, padding_mode='border')
        warped_mask = F.grid_sample(cm, grid, padding_mode='zeros')
        warped_grid = F.grid_sample(im_g, grid, padding_mode='zeros')
        overlay = 0.7 * warped_cloth + 0.3 * im

        visuals = [[im_h, shape, im_pose],
                   [c, warped_cloth, im_c],
                   [warped_grid, (warped_cloth+im)*0.5, im]]

        save_images(warped_cloth, im_names, warp_cloth_dir)
        save_images(warped_mask * 2 - 1, im_names, warp_mask_dir)
        save_images(shape_ori.cpu() * 0.2 + warped_cloth * 0.8, im_names, result_dir1)
        save_images(warped_grid, im_names, warped_grid_dir)
        save_images(overlay, im_names, overlayed_TPS_dir)

        if (step+1) % opt.display_count == 0:
            board_add_images(board, 'combine', visuals, step+1)
            t = time.time() - iter_start_time
            print('step: %8d, time: %.3f' % (step+1, t), flush=True)

def test_tom(opt, test_loader, model, board):
    """Run the TOM model test (CPU only)"""
    model.to('cpu')
    model.eval()

    save_dir = os.path.join(opt.result_dir, opt.name, opt.datamode)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    try_on_dir = os.path.join(save_dir, 'try-on')
    if not os.path.exists(try_on_dir):
        os.makedirs(try_on_dir)
    p_rendered_dir = os.path.join(save_dir, 'p_rendered')
    if not os.path.exists(p_rendered_dir):
        os.makedirs(p_rendered_dir)
    m_composite_dir = os.path.join(save_dir, 'm_composite')
    if not os.path.exists(m_composite_dir):
        os.makedirs(m_composite_dir)
    im_pose_dir = os.path.join(save_dir, 'im_pose')
    if not os.path.exists(im_pose_dir):
        os.makedirs(im_pose_dir)
    shape_dir = os.path.join(save_dir, 'shape')
    if not os.path.exists(shape_dir):
        os.makedirs(shape_dir)
    im_h_dir = os.path.join(save_dir, 'im_h')
    if not os.path.exists(im_h_dir):
        os.makedirs(im_h_dir)  # for test data

    print('Dataset size: %05d!' % (len(test_loader.dataset)), flush=True)
    for step, inputs in enumerate(test_loader.data_loader):
        iter_start_time = time.time()

        im_names = inputs['im_name']
        im = inputs['image'].to('cpu')
        im_pose = inputs['pose_image'].to('cpu')
        im_h = inputs['head'].to('cpu')
        shape = inputs['shape'].to('cpu')

        agnostic = inputs['agnostic'].to('cpu')
        c = inputs['cloth'].to('cpu')
        cm = inputs['cloth_mask'].to('cpu')

        # outputs = model(torch.cat([agnostic, c], 1))  # CP-VTON
        outputs = model(torch.cat([agnostic, c, cm], 1))  # CP-VTON+
        p_rendered, m_composite = torch.split(outputs, 3, 1)
        p_rendered = F.tanh(p_rendered)
        m_composite = F.sigmoid(m_composite)
        p_tryon = c * m_composite + p_rendered * (1 - m_composite)

        visuals = [[im_h, shape, im_pose],
                   [c, 2*cm-1, m_composite],
                   [p_rendered, p_tryon, im]]

        save_images(p_tryon, im_names, try_on_dir)
        save_images(im_h, im_names, im_h_dir)
        save_images(shape, im_names, shape_dir)
        save_images(im_pose, im_names, im_pose_dir)
        save_images(m_composite, im_names, m_composite_dir)
        save_images(p_rendered, im_names, p_rendered_dir)  # For test data

        if (step+1) % opt.display_count == 0:
            board_add_images(board, 'combine', visuals, step+1)
            t = time.time() - iter_start_time
            print('step: %8d, time: %.3f' % (step+1, t), flush=True)

def run_gmm():
    """Run the GMM model with predefined options (CPU only)"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import os
    from tensorboardX import SummaryWriter
    from GmmTom.cp_dataset import CPDataset, CPDataLoader
    from GmmTom.networks import GMM, load_checkpoint
    from GmmTom.visualization import board_add_image, board_add_images, save_images
    print("Starting GMM process...")
    opt = get_gmm_opt()
    print(opt)
    print("Start to test stage: %s, named: %s!" % (opt.stage, opt.name))

    # create dataset
    test_dataset = CPDataset(opt)

    # create dataloader
    test_loader = CPDataLoader(opt, test_dataset)

    # visualization
    if not os.path.exists(opt.tensorboard_dir):
        os.makedirs(opt.tensorboard_dir)
    board = SummaryWriter(logdir=os.path.join(opt.tensorboard_dir, opt.name))

    # create model & test
    model = GMM(opt)
    load_checkpoint(model, opt.checkpoint)
    with torch.no_grad():
        test_gmm(opt, test_loader, model, board)

    print('Finished GMM test, named: %s!' % opt.name)
    # Final output file path (update if needed)
    tryon_path = os.path.join('GmmTom', 'result', 'TOM', 'test', 'try-on', 'human_input.jpg')
    print(f"[GMM] Checking for try-on result at: {tryon_path}")
    if os.path.exists(tryon_path):
        print("[GMM] Try-on result found.")
    else:
        print("[GMM] Try-on result NOT found!")
    return tryon_path

def run_tom():
    """Run the TOM model with predefined options (CPU only)"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import os
    from tensorboardX import SummaryWriter
    from GmmTom.cp_dataset import CPDataset, CPDataLoader
    from GmmTom.networks import UnetGenerator, load_checkpoint
    from GmmTom.visualization import board_add_image, board_add_images, save_images
    print("Starting TOM process...")
    opt = get_tom_opt()
    print(opt)
    print("Start to test stage: %s, named: %s!" % (opt.stage, opt.name))

    # create dataset
    test_dataset = CPDataset(opt)

    # create dataloader
    test_loader = CPDataLoader(opt, test_dataset)

    # visualization
    if not os.path.exists(opt.tensorboard_dir):
        os.makedirs(opt.tensorboard_dir)
    board = SummaryWriter(logdir=os.path.join(opt.tensorboard_dir, opt.name))

    # create model & test
    model = UnetGenerator(26, 4, 6, ngf=64, norm_layer=nn.InstanceNorm2d)  # CP-VTON+
    load_checkpoint(model, opt.checkpoint)
    with torch.no_grad():
        test_tom(opt, test_loader, model, board)

    print('Finished TOM test, named: %s!' % opt.name)
    # Final output file path (update if needed)
    tryon_path = os.path.join(opt.result_dir, opt.name, opt.datamode, 'try-on', 'human_input.jpg')
    print(f"[TOM] Checking for try-on result at: {tryon_path}")
    if os.path.exists(tryon_path):
        print("[TOM] Try-on result found.")
    else:
        print("[TOM] Try-on result NOT found!")
    return tryon_path
