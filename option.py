import argparse
import torch


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1', 'y'):
        return True
    if v.lower() in ('no', 'false', 'f', '0', 'n'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_gpu_ids(gpu_ids_str):
    gpu_ids = []
    for s in str(gpu_ids_str).split(','):
        s = s.strip()
        if not s:
            continue
        gid = int(s)
        if gid >= 0:
            gpu_ids.append(gid)
    return gpu_ids


def get_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Basic / experiment
    parser.add_argument('--name', type=str, default='ofdm_semantic_optimized_v2')
    parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints')
    parser.add_argument('--isTrain', type=str2bool, default=True)
    parser.add_argument('--continue_train', type=str2bool, default=False)
    parser.add_argument('--epoch', type=str, default='latest')
    parser.add_argument('--load_iter', type=int, default=0)
    parser.add_argument('--verbose', type=str2bool, default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume_path', type=str, default='')

    # Device
    parser.add_argument('--gpu_ids', type=str, default='0')

    # Dataset / dataloader
    parser.add_argument('--data_root', type=str, default='./data/tiny-imagenet-200')
    parser.add_argument('--image_size', type=int, default=64)
    parser.add_argument('--num_classes', type=int, default=200)
    parser.add_argument('--users', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--pin_memory', type=str2bool, default=True)
    parser.add_argument('--prefetch_factor', type=int, default=2,
                        help='DataLoader prefetch_factor when num_workers > 0')

    # Training
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--beta1', type=float, default=0.5)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--save_freq', type=int, default=1)
    parser.add_argument('--log_interval', type=int, default=20)
    parser.add_argument('--best_metric', type=str, default='val_loss', choices=['val_loss', 'val_psnr'])

    # Scheduler compatibility
    parser.add_argument('--lr_policy', type=str, default='linear', choices=['linear', 'step', 'plateau', 'cosine'])
    parser.add_argument('--epoch_count', type=int, default=1)
    parser.add_argument('--n_epochs', type=int, default=50)
    parser.add_argument('--n_epochs_decay', type=int, default=50)
    parser.add_argument('--lr_decay_iters', type=int, default=10)

    # Old framework compatibility
    parser.add_argument('--input_nc', type=int, default=3)
    parser.add_argument('--output_nc', type=int, default=3)
    parser.add_argument('--ngf', type=int, default=64)
    parser.add_argument('--max_ngf', type=int, default=256)
    parser.add_argument('--ndf', type=int, default=64)
    parser.add_argument('--n_downsample', type=int, default=2)
    parser.add_argument('--C_channel', type=int, default=16)
    parser.add_argument('--n_blocks', type=int, default=2)
    parser.add_argument('--n_layers_D', type=int, default=3)
    parser.add_argument('--norm', type=str, default='instance', choices=['instance', 'batch', 'none'])
    parser.add_argument('--init_type', type=str, default='kaiming', choices=['normal', 'xavier', 'kaiming', 'orthogonal'])
    parser.add_argument('--init_gain', type=float, default=0.02)
    parser.add_argument('--first_kernel', type=int, default=7)
    parser.add_argument('--first_add_C', type=int, default=0)
    parser.add_argument('--activation', type=str, default='sigmoid', choices=['sigmoid', 'tanh'])

    # ViT attention / cached patch scores
    parser.add_argument('--use_vit_attention', type=str2bool, default=True)
    parser.add_argument('--vit_model_name', type=str, default='deit_tiny_patch16_224.fb_in1k')
    parser.add_argument('--vit_input_size', type=int, default=224)
    parser.add_argument('--tx_patch_grid', type=int, default=8)
    parser.add_argument('--freeze_vit', type=str2bool, default=True)
    parser.add_argument('--use_pretrained_vit', type=str2bool, default=True)

    # Shared channel feature for BS
    parser.add_argument('--use_log_channel_feature', type=str2bool, default=True)
    parser.add_argument('--normalize_channel_feature', type=str2bool, default=True)
    parser.add_argument('--bs_channel_feature_mode', type=str, default='normalized_plus_raw',
                        choices=['normalized', 'raw', 'normalized_plus_raw'],
                        help='normalized_plus_raw returns [B,U,M,4] with norm/raw/mean/std features')
    parser.add_argument('--channel_beta_min', type=float, default=0.1,
                        help='Minimum per-user large-scale channel gain beta. Smaller values create weaker users.')
    parser.add_argument('--channel_beta_max', type=float, default=4.0,
                        help='Maximum per-user large-scale channel gain beta. Larger values create stronger users.')
    parser.add_argument('--channel_beta_mode', type=str, default='random', choices=['none', 'random', 'sorted'],
                        help=(
                            'Large-scale channel disparity mode. '
                            'none: all users beta=1; random: each sample/user draws beta uniformly; '
                            'sorted: deterministic user profile beta_max -> beta_min.'
                        ))

    # BS subcarrier allocator
    parser.add_argument('--bs_semantic_dim', type=int, default=64)
    parser.add_argument('--bs_channel_dim', type=int, default=32)
    parser.add_argument('--bs_fusion_hidden_dim', type=int, default=64)
    parser.add_argument('--bs_dropout', type=float, default=0.0)
    parser.add_argument('--bs_softmax_temperature', type=float, default=1.0)

    # OFDM / Channel
    parser.add_argument('--P', type=int, default=1)
    parser.add_argument('--S', type=int, default=6)
    parser.add_argument('--M', type=int, default=256)
    parser.add_argument('--K', type=int, default=16)
    parser.add_argument('--L', type=int, default=8)
    parser.add_argument('--decay', type=float, default=4.0)
    parser.add_argument('--N_pilot', type=int, default=1)
    parser.add_argument('--snr', type=float, default=10.0)
    parser.add_argument('--is_clip', type=str2bool, default=False)
    parser.add_argument('--pilot_path', type=str, default='./models/Pilot_bit.pt')
    parser.add_argument('--equalizer', type=str, default='mmse', choices=['zf', 'mmse'])
    parser.add_argument('--channel_forward_mode', type=str, default='freq', choices=['time', 'freq'],
                        help='freq is a faster CP-OFDM equivalent when K >= L - 1; time keeps waveform convolution')

    # MS encoder / demapper / decoder
    parser.add_argument('--ms_q_patch', type=int, default=8,
                        help='8 makes the resource bottleneck active with default M=256,S=6,U=4')
    parser.add_argument('--ms_patch_encoder_hidden', type=int, default=128)
    parser.add_argument('--ms_patch_latent_dim', type=int, default=32)
    parser.add_argument('--ms_normalize_patch_symbols', type=str2bool, default=True)
    parser.add_argument('--ms_soft_prefix_tau', type=float, default=0.25)
    parser.add_argument('--ms_use_st_prefix', type=str2bool, default=True)
    parser.add_argument('--rx_patch_token_dim', type=int, default=128)
    parser.add_argument('--rx_decoder_hidden', type=int, default=128)
    parser.add_argument('--rx_use_reliability', type=str2bool, default=True)
    parser.add_argument('--rx_decoder_res_blocks', type=int, default=2)

    # Loss / objective
    parser.add_argument('--recon_loss', type=str, default='mse', choices=['mse', 'l1'])
    parser.add_argument('--lambda_recon', type=float, default=1.0)
    parser.add_argument('--lambda_fairness', type=float, default=0.01)
    parser.add_argument('--lambda_sharpness', type=float, default=0.0)

    # Training behavior / hard-soft control and curriculum
    parser.add_argument('--train_hard_alloc', type=str2bool, default=True)
    parser.add_argument('--fixed_alloc_epochs', type=int, default=3,
                        help='Initial epochs with deterministic equal allocation before learning BS allocator')
    parser.add_argument('--fixed_alloc_strategy', type=str, default='round_robin', choices=['round_robin'])
    parser.add_argument('--alloc_temperature_start', type=float, default=1.5)
    parser.add_argument('--alloc_temperature_end', type=float, default=0.7)
    parser.add_argument('--alloc_temperature_anneal_epochs', type=int, default=20)
    parser.add_argument('--lambda_sharpness_start_epoch', type=int, default=6)
    parser.add_argument('--val_channel_seed', type=int, default=12345,
                        help='>=0 makes validation channel/noise sampling deterministic each epoch')

    # Module train / freeze control
    parser.add_argument('--train_bs_allocator', type=str2bool, default=True)
    parser.add_argument('--train_ms_patch_encoder', type=str2bool, default=True)
    parser.add_argument('--train_ms_symbol_head', type=str2bool, default=True)
    parser.add_argument('--train_rx_decoder', type=str2bool, default=True)

    args = parser.parse_args()
    args.gpu_ids = parse_gpu_ids(args.gpu_ids)
    if len(args.gpu_ids) > 0 and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_ids[0])
    args.SNR = args.snr
    return args


if __name__ == '__main__':
    opt = get_args()
    print(opt)
