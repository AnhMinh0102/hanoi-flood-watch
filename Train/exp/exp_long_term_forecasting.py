from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.losses import WeightedFloodLoss
from utils.tools import EarlyStopping, adjust_learning_rate, AverageMeter
import csv
import json
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self, dataset=None):
        loss_name = getattr(self.args, 'loss', 'WeightedMSE')
        loss_lower = loss_name.lower()
        if loss_lower in ('weightedmse', 'weightedl1', 'weightedmae', 'weightedhuber'):
            if loss_lower == 'weightedmse':
                base_type = 'mse'
            elif loss_lower in ('weightedl1', 'weightedmae'):
                base_type = 'l1'
            else:
                base_type = 'huber'

            scaler = getattr(dataset, 'scaler', None) if dataset is not None else None
            scaler_mean = getattr(scaler, 'mean_', None) if scaler is not None else None
            scaler_scale = getattr(scaler, 'scale_', None) if scaler is not None else None
            flood_indices = getattr(dataset, 'flood_indices', None) if dataset is not None else None

            criterion = WeightedFloodLoss(
                loss_type=base_type,
                weight_mode=getattr(self.args, 'weight_mode', 'tier'),
                w_zero=getattr(self.args, 'w_zero', 1.0),
                w_light=getattr(self.args, 'w_light', 5.0),
                w_warning=getattr(self.args, 'w_warning', 15.0),
                w_severe=getattr(self.args, 'w_severe', 30.0),
                w_extreme=getattr(self.args, 'w_extreme', 50.0),
                alpha=getattr(self.args, 'weight_alpha', 1.0),
                flood_channel_weight=getattr(self.args, 'flood_channel_weight', 2.0),
                underpred_penalty=getattr(self.args, 'underpred_penalty', 1.5),
                huber_delta=getattr(self.args, 'huber_delta', 1.0),
                flood_indices=flood_indices,
                scaler_mean=scaler_mean,
                scaler_scale=scaler_scale,
                features=self.args.features,
            ).to(self.device)
            return criterion
        elif loss_lower in ('mae', 'l1'):
            return nn.L1Loss()
        elif loss_lower == 'huber':
            return nn.HuberLoss(delta=getattr(self.args, 'huber_delta', 1.0))
        return nn.MSELoss()

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = AverageMeter()
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                loss = criterion(outputs, batch_y)
                total_loss.update(loss.item(), batch_x.size(0))
        total_loss = total_loss.avg
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion(train_data)

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        results_dir = os.path.join(getattr(self.args, 'results_dir', './results/'), setting)
        os.makedirs(results_dir, exist_ok=True)
        history = []
        grad_clip = float(getattr(self.args, 'grad_clip', 1.0))

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss_meter = AverageMeter()

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad(set_to_none=True)
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)

                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)

                loss_float = loss.item()
                train_loss_meter.update(loss_float, batch_x.size(0))

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss_float))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(model_optim)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    model_optim.step()

            epoch_duration = time.time() - epoch_time
            print("Epoch: {} cost time: {}".format(epoch + 1, epoch_duration))
            train_loss = train_loss_meter.avg
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)
            current_lr = model_optim.param_groups[0]['lr']

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            history.append({
                'epoch': epoch + 1,
                'train_loss': float(train_loss),
                'vali_loss': float(vali_loss),
                'test_loss': float(test_loss),
                'lr': float(current_lr),
                'epoch_time_s': round(epoch_duration, 3),
            })
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        history_path = os.path.join(results_dir, 'train_history.csv')
        if history:
            with open(history_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)
            print('Saved training history to {}'.format(history_path))

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        if not self.args.save_model:
            import shutil
            shutil.rmtree(path)
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        mse_loss = nn.MSELoss()
        mae_loss = nn.L1Loss()
        weighted_criterion = self._select_criterion(test_data)
        mse = AverageMeter()
        mae = AverageMeter()
        w_loss_meter = AverageMeter()

        flood_indices = getattr(test_data, 'flood_indices', None)
        scaler = getattr(test_data, 'scaler', None)
        has_flood_channels = flood_indices is not None and len(flood_indices) > 0
        if has_flood_channels and scaler is not None:
            sc_mean = torch.as_tensor(scaler.mean_, dtype=torch.float32, device=self.device)
            sc_scale = torch.as_tensor(scaler.scale_, dtype=torch.float32, device=self.device)
            if self.args.features == 'MS':
                sc_mean = sc_mean[-1:]
                sc_scale = sc_scale[-1:]
                flood_idx_tensor = torch.tensor([0], dtype=torch.long, device=self.device)
            else:
                flood_idx_tensor = torch.tensor(flood_indices, dtype=torch.long, device=self.device)
        else:
            flood_idx_tensor = None

        flood_sq_err_sum = 0.0
        flood_abs_err_sum = 0.0
        flood_pos_count = 0
        thresholds = [5.0, 10.0]
        tp = {t: 0 for t in thresholds}
        fp = {t: 0 for t in thresholds}
        fn = {t: 0 for t in thresholds}

        preds_list = []
        trues_list = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                mse.update(mse_loss(outputs, batch_y).item(), batch_x.size(0))
                mae.update(mae_loss(outputs, batch_y).item(), batch_x.size(0))
                w_loss_meter.update(weighted_criterion(outputs, batch_y).item(), batch_x.size(0))

                if flood_idx_tensor is not None:
                    out_cm = outputs * sc_scale.view(1, 1, -1) + sc_mean.view(1, 1, -1)
                    gt_cm = batch_y * sc_scale.view(1, 1, -1) + sc_mean.view(1, 1, -1)
                    out_f = out_cm[:, :, flood_idx_tensor]
                    gt_f = gt_cm[:, :, flood_idx_tensor]
                    preds_list.append(out_f.detach().cpu().numpy())
                    trues_list.append(gt_f.detach().cpu().numpy())
                    pos_mask = gt_f > 0.0
                    if pos_mask.any():
                        err = out_f[pos_mask] - gt_f[pos_mask]
                        flood_sq_err_sum += (err ** 2).sum().item()
                        flood_abs_err_sum += err.abs().sum().item()
                        flood_pos_count += int(pos_mask.sum().item())
                    for t in thresholds:
                        p_bin = out_f >= t
                        g_bin = gt_f >= t
                        tp[t] += int((p_bin & g_bin).sum().item())
                        fp[t] += int((p_bin & (~g_bin)).sum().item())
                        fn[t] += int(((~p_bin) & g_bin).sum().item())
                else:
                    preds_list.append(outputs.detach().cpu().numpy())
                    trues_list.append(batch_y.detach().cpu().numpy())

        mse_val = float(mse.avg)
        mae_val = float(mae.avg)
        w_loss_avg = float(w_loss_meter.avg)
        print('mse:{}, mae:{}, weighted_loss:{}'.format(mse_val, mae_val, w_loss_avg))

        metrics = {
            'setting': setting,
            'mse': mse_val,
            'mae': mae_val,
            'weighted_loss': w_loss_avg,
        }

        if flood_pos_count > 0:
            flood_mse_cm2 = flood_sq_err_sum / flood_pos_count
            flood_mae_cm = flood_abs_err_sum / flood_pos_count
            print('flood_only_samples:{}, flood_only_mse_cm2:{:.4f}, flood_only_mae_cm:{:.4f}'.format(
                flood_pos_count, flood_mse_cm2, flood_mae_cm))
            metrics['flood_only_samples'] = flood_pos_count
            metrics['flood_only_mse_cm2'] = float(flood_mse_cm2)
            metrics['flood_only_mae_cm'] = float(flood_mae_cm)
            metrics['flood_thresholds'] = {}
            for t in thresholds:
                denom_p = tp[t] + fp[t]
                denom_r = tp[t] + fn[t]
                denom_csi = tp[t] + fp[t] + fn[t]
                prec = tp[t] / denom_p if denom_p > 0 else 0.0
                rec = tp[t] / denom_r if denom_r > 0 else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                csi = tp[t] / denom_csi if denom_csi > 0 else 0.0
                print('flood_threshold>={:.0f}cm | Precision:{:.4f}, Recall:{:.4f}, F1:{:.4f}, CSI:{:.4f}'.format(
                    t, prec, rec, f1, csi))
                metrics['flood_thresholds'][f'>={int(t)}cm'] = {
                    'tp': tp[t], 'fp': fp[t], 'fn': fn[t],
                    'precision': float(prec), 'recall': float(rec),
                    'f1': float(f1), 'csi': float(csi),
                }

        results_dir = os.path.join(getattr(self.args, 'results_dir', './results/'), setting)
        os.makedirs(results_dir, exist_ok=True)
        metrics['args'] = {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v))
                           for k, v in vars(self.args).items()}
        with open(os.path.join(results_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        with open(os.path.join(results_dir, 'metrics.txt'), 'w', encoding='utf-8') as f:
            for k, v in metrics.items():
                if k != 'args':
                    f.write(f'{k}: {v}\n')
        if preds_list:
            preds_arr = np.concatenate(preds_list, axis=0)
            trues_arr = np.concatenate(trues_list, axis=0)
            if flood_idx_tensor is not None:
                np.save(os.path.join(results_dir, 'flood_preds_cm.npy'), preds_arr)
                np.save(os.path.join(results_dir, 'flood_trues_cm.npy'), trues_arr)
            else:
                np.save(os.path.join(results_dir, 'preds.npy'), preds_arr)
                np.save(os.path.join(results_dir, 'trues.npy'), trues_arr)
        print('Saved test metrics & predictions to {}'.format(results_dir))

        return
