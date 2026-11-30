import argparse
import os
import random

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

fix_seed = 2021
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)
torch.set_num_threads(6)
parser = argparse.ArgumentParser(description='SOFTS')
# basic config
parser.add_argument('--task_name', type=str, default='long_term_forecast',
                    help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model', type=str, required=True, default='Autoformer',
                    help='model name, options: [Autoformer, Transformer, TimesNet]')
# data loader
parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
parser.add_argument('--features', type=str, default='M',
                    help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--freq', type=str, default='h',
                    help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
# forecasting task
parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
# model define
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
parser.add_argument('--c_out', type=int, default=7, help='output size')
parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
parser.add_argument('--d_core', type=int, default=512, help='dimension of core')
parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
parser.add_argument('--d_layers', type=int, default=2, help='num of DINOv3 decoder layers')
parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--factor', type=int, default=1, help='attn factor')
parser.add_argument('--distil', action='store_false',
                    help='whether to use distilling in encoder, using this argument means not using distilling',
                    default=True)
parser.add_argument('--dropout', type=float, default=0.0, help='dropout')
parser.add_argument('--embed', type=str, default='timeF',
                    help='time features encoding, options:[timeF, fixed, learned]')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
parser.add_argument('--attention_type', type=str, default="full", help='the attention type of transformer')
parser.add_argument('--use_norm', type=int, default=True, help='use norm and denorm')

# DINOv3 decoder config
parser.add_argument('--dinov3_hidden_size', type=int, default=0,
                    help='DINOv3 decoder hidden size (0 means match d_model)')
parser.add_argument('--dinov3_heads', type=int, default=8,
                    help='number of attention heads in DINOv3 decoder')
parser.add_argument('--dinov3_register_tokens', type=int, default=4,
                    help='number of learnable register tokens in DINOv3 decoder')
parser.add_argument('--dinov3_use_gated_mlp', action='store_true', default=False,
                    help='use SwiGLU gated MLP in DINOv3 decoder blocks')
parser.add_argument('--dinov3_drop_path', type=float, default=0.0,
                    help='stochastic depth drop path rate for DINOv3 decoder')
parser.add_argument('--dinov3_pretrained', type=str, default='',
                    help='optional HuggingFace model id or local path for pretrained DINOv3ViTModel')
parser.add_argument('--freeze_dinov3', action='store_true', default=False,
                    help='freeze DINOv3 decoder backbone weights')

# optimization
parser.add_argument('--num_workers', type=int, default=4, help='data loader num workers')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=20, help='train epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='WeightedMSE',
                    help='loss function: [WeightedMSE, WeightedL1, WeightedHuber, MSE, MAE, Huber]')
parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
parser.add_argument('--grad_clip', type=float, default=1.0, help='gradient clipping max norm (0 to disable)')
parser.add_argument('--results_dir', type=str, default='./results/', help='directory to save training history and test results')

# Weighted flood loss config
parser.add_argument('--weight_mode', type=str, default='tier',
                    help='weighting strategy: [tier, linear, exp, binary]')
parser.add_argument('--w_zero', type=float, default=1.0, help='weight for zero/dry steps (0 cm)')
parser.add_argument('--w_light', type=float, default=5.0, help='weight for light flood (0 < y < 10 cm)')
parser.add_argument('--w_warning', type=float, default=15.0, help='weight for warning flood (10 <= y < 25 cm)')
parser.add_argument('--w_severe', type=float, default=30.0, help='weight for severe flood (25 <= y < 40 cm)')
parser.add_argument('--w_extreme', type=float, default=50.0, help='weight for extreme flood (y >= 40 cm)')
parser.add_argument('--weight_alpha', type=float, default=1.0, help='slope/exponent factor for linear or exp weight_mode')
parser.add_argument('--flood_channel_weight', type=float, default=2.0,
                    help='extra loss multiplier for flood_* channels vs weather drivers')
parser.add_argument('--underpred_penalty', type=float, default=1.5,
                    help='asymmetric penalty multiplier when under-predicting active flood events')
parser.add_argument('--huber_delta', type=float, default=1.0, help='delta/beta for Huber loss')

# HanoiFlood dataset options
parser.add_argument('--scale', type=int, default=1, help='whether to scale features in HanoiFlood dataset')
parser.add_argument('--train_ratio', type=float, default=0.75, help='train split ratio for HanoiFlood')
parser.add_argument('--val_ratio', type=float, default=0.13, help='val split ratio for HanoiFlood')
parser.add_argument('--flood_scale_mode', type=str, default='shared',
                    help='scaling mode for flood_* columns in HanoiFlood: [shared, per_channel]')
parser.add_argument('--flood_norm_factor', type=float, default=10.0,
                    help='divisor (cm) for shared flood scaling in HanoiFlood')

# GPU
parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
parser.add_argument('--gpu', type=int, default=0, help='gpu')
parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

parser.add_argument('--save_model', action='store_true')

args = parser.parse_args()
args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
if args.use_gpu and args.use_multi_gpu:
    args.devices = args.devices.replace(' ', '')
    device_ids = args.devices.split(',')
    args.device_ids = [int(id_) for id_ in device_ids]
    args.gpu = args.device_ids[0]
print('Args in experiment:')
print(args)
Exp = Exp_Long_Term_Forecast


def train(args=args):
    setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}'.format(
        args.task_name,
        args.model_id,
        args.model,
        args.data,
        args.features,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.d_model,
        args.e_layers,
        args.d_layers,
        args.d_ff,
        args.factor,
        args.embed,
        args.distil,
        args.des)
    exp = Exp(args)  # set experiments
    print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
    exp.train(setting)
    print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
    exp.test(setting)
    torch.cuda.empty_cache()


if args.is_training:
    train(args)
else:
    setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}'.format(
        args.task_name,
        args.model_id,
        args.model,
        args.data,
        args.features,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.d_model,
        args.e_layers,
        args.d_layers,
        args.d_ff,
        args.factor,
        args.embed,
        args.distil,
        args.des)
    exp = Exp(args)  # set experiments
    print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
    exp.test(setting, test=1)
    torch.cuda.empty_cache()
