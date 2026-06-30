import torch.nn as nn
from torch.nn import functional as F
import torchvision.transforms as transforms

from detr.main import build_ACT_model_and_optimizer, build_CNNMLP_model_and_optimizer
import IPython
e = IPython.embed

class ACTPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        print(args_override)
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        self.model = model # CVAE decoder
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.force_aux_weight = float(args_override.get('force_aux_weight', 0.0))
        self.contact_aux_weight = float(args_override.get('contact_aux_weight', 0.0))
        print(
            f'KL Weight {self.kl_weight}, '
            f'Force Aux Weight {self.force_aux_weight}, '
            f'Contact Aux Weight {self.contact_aux_weight}'
        )

    def __call__(
        self,
        qpos,
        image,
        actions=None,
        is_pad=None,
        roi_state=None,
        force_targets=None,
        contact_targets=None,
    ):
        env_state = None
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        if actions is not None: # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]
            if force_targets is not None:
                force_targets = force_targets[:, :self.model.num_queries]
            if contact_targets is not None:
                contact_targets = contact_targets[:, :self.model.num_queries]

            model_outputs = self.model(
                qpos, image, env_state, actions, is_pad, roi_state=roi_state
            )
            a_hat, is_pad_hat, (mu, logvar) = model_outputs[:3]
            force_hat = model_outputs[3] if len(model_outputs) > 3 else None
            contact_hat = model_outputs[4] if len(model_outputs) > 4 else None
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight
            valid_mask = ~is_pad.unsqueeze(-1)
            if force_hat is not None and force_targets is not None:
                force_loss = F.mse_loss(force_hat, force_targets, reduction='none')
                force_loss = (force_loss * valid_mask).mean()
                loss_dict['force'] = force_loss
                loss_dict['loss'] = loss_dict['loss'] + force_loss * self.force_aux_weight
            if contact_hat is not None and contact_targets is not None:
                contact_loss = F.binary_cross_entropy_with_logits(
                    contact_hat,
                    contact_targets,
                    reduction='none',
                )
                contact_loss = (contact_loss * valid_mask).mean()
                loss_dict['contact'] = contact_loss
                loss_dict['loss'] = loss_dict['loss'] + contact_loss * self.contact_aux_weight
            return loss_dict
        else: # inference time
            model_outputs = self.model(
                qpos, image, env_state, roi_state=roi_state
            )
            a_hat = model_outputs[0]
            return a_hat

    def configure_optimizers(self):
        return self.optimizer

# class ACTPolicy(nn.Module):
#     def __init__(self, args_override):
#         super().__init__()
#         print(args_override)
#         model, optimizer = build_ACT_model_and_optimizer(args_override)
#         self.model = model # CVAE decoder
#         self.optimizer = optimizer
#         self.kl_weight = args_override['kl_weight']
#         print(f'KL Weight {self.kl_weight}')

#     def __call__(self, qpos, image, actions=None, is_pad=None):
#         env_state = None
#         normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                                          std=[0.229, 0.224, 0.225])
#         image = normalize(image)
#         if actions is not None: # training time
#             actions = actions[:, :self.model.num_queries]
#             is_pad = is_pad[:, :self.model.num_queries]

#             a_hat, is_pad_hat, (mu, logvar) = self.model(qpos, image, env_state, actions, is_pad)
#             total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
#             loss_dict = dict()
            
#             # 将 L1 Loss 改为 L2 Loss (MSE)
#             all_mse = F.mse_loss(actions, a_hat, reduction='none')
#             mse = (all_mse * ~is_pad.unsqueeze(-1)).mean()
#             loss_dict['mse'] = mse  # 将键名从 'l1' 改为 'mse'
            
#             loss_dict['kl'] = total_kld[0]
#             loss_dict['loss'] = loss_dict['mse'] + loss_dict['kl'] * self.kl_weight
#             return loss_dict
#         else: # inference time
#             a_hat, _, (_, _) = self.model(qpos, image, env_state) # no action, sample from prior
#             return a_hat

#     def configure_optimizers(self):
#         return self.optimizer



class CNNMLPPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_CNNMLP_model_and_optimizer(args_override)
        self.model = model # decoder
        self.optimizer = optimizer

    def __call__(self, qpos, image, actions=None, is_pad=None):
        env_state = None # TODO
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        if actions is not None: # training time
            actions = actions[:, 0]
            a_hat = self.model(qpos, image, env_state, actions)
            mse = F.mse_loss(actions, a_hat)
            loss_dict = dict()
            loss_dict['mse'] = mse
            loss_dict['loss'] = loss_dict['mse']
            return loss_dict
        else: # inference time
            a_hat = self.model(qpos, image, env_state) # no action, sample from prior
            return a_hat

    def configure_optimizers(self):
        return self.optimizer

def kl_divergence(mu, logvar):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld
