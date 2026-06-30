# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DETR model and criterion classes.
"""
import torch
from torch import nn
from torch.autograd import Variable
from .backbone import build_backbone
from .transformer import build_transformer, TransformerEncoder, TransformerEncoderLayer

import numpy as np

import IPython
e = IPython.embed


def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    eps = Variable(std.data.new(std.size()).normal_())
    return mu + std * eps


def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


class DETRVAE(nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(
        self,
        backbones,
        transformer,
        encoder,
        qpos_dim,
        action_dim,
        roi_state_dim,
        num_queries,
        camera_names,
        camera_backbone_ids=None,
        state_token_dims=None,
        force_aux_dim=0,
        contact_aux_dim=0,
    ):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            qpos_dim: robot joint state dimension
            action_dim: action dimension
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.qpos_dim = qpos_dim
        self.action_dim = action_dim
        self.roi_state_dim = roi_state_dim
        self.state_token_dims = list(state_token_dims or [])
        if self.state_token_dims and sum(self.state_token_dims) != qpos_dim:
            raise ValueError("state_token_dims must sum to qpos_dim")
        if camera_backbone_ids is None:
            camera_backbone_ids = list(range(len(camera_names)))
        if len(camera_backbone_ids) != len(camera_names):
            raise ValueError("camera_backbone_ids must match camera_names")
        if camera_backbone_ids:
            expected_ids = set(range(max(camera_backbone_ids) + 1))
            if set(camera_backbone_ids) != expected_ids:
                raise ValueError("camera_backbone_ids must be contiguous and start at zero")
        if backbones is not None and len(backbones) != len(set(camera_backbone_ids)):
            raise ValueError("registered backbones do not match camera_backbone_ids")
        self.camera_backbone_ids = list(camera_backbone_ids)
        self.transformer = transformer
        self.encoder = encoder
        hidden_dim = transformer.d_model
        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.force_aux_dim = int(force_aux_dim or 0)
        self.contact_aux_dim = int(contact_aux_dim or 0)
        self.force_head = (
            nn.Linear(hidden_dim, self.force_aux_dim) if self.force_aux_dim > 0 else None
        )
        self.contact_head = (
            nn.Linear(hidden_dim, self.contact_aux_dim) if self.contact_aux_dim > 0 else None
        )
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            if self.state_token_dims:
                self.input_proj_state_tokens = nn.ModuleList(
                    nn.Linear(dim, hidden_dim) for dim in self.state_token_dims
                )
                self.input_proj_robot_state = None
            else:
                self.input_proj_state_tokens = None
                self.input_proj_robot_state = nn.Linear(qpos_dim, hidden_dim)
        else:
            self.input_proj_robot_state = nn.Linear(qpos_dim, hidden_dim)
            self.input_proj_env_state = nn.Linear(qpos_dim, hidden_dim)
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        self.encoder_action_proj = nn.Linear(action_dim, hidden_dim)
        self.encoder_joint_proj = nn.Linear(qpos_dim, hidden_dim)
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        if roi_state_dim > 0:
            self.input_proj_roi_state = nn.Linear(roi_state_dim, hidden_dim)
        else:
            self.input_proj_roi_state = None
        state_conditioning_count = len(self.state_token_dims) if self.state_token_dims else 1
        self.additional_pos_embed = nn.Embedding(
            1 + state_conditioning_count + int(roi_state_dim > 0),
            hidden_dim,
        )

    def forward(self, qpos, image, env_state, actions=None, is_pad=None, roi_state=None):
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        if self.roi_state_dim > 0 and roi_state is None:
            raise ValueError("roi_state is required when roi_state_dim is enabled")
        if self.roi_state_dim == 0 and roi_state is not None:
            raise ValueError("roi_state was provided to a model without ROI conditioning")

        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_action_proj(actions) # (bs, seq, hidden_dim)
            qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            cls_embed = self.cls_embed.weight # (1, hidden_dim)
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1) # (bs, seq+1, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            cls_joint_is_pad = torch.full((bs, 2), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_joint_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
        else:
            mu = logvar = None
            latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)

        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            for cam_id, cam_name in enumerate(self.camera_names):
                backbone_id = self.camera_backbone_ids[cam_id]
                features, pos = self.backbones[backbone_id](image[:, cam_id])
                features = features[0] # take the last layer feature
                pos = pos[0]
                all_cam_features.append(self.input_proj(features))
                all_cam_pos.append(pos)
            # proprioception features
            conditioning_inputs = [latent_input]
            if self.input_proj_state_tokens is not None:
                start = 0
                for token_dim, token_proj in zip(self.state_token_dims, self.input_proj_state_tokens):
                    state_token = qpos[:, start:start + token_dim]
                    conditioning_inputs.append(token_proj(state_token))
                    start += token_dim
            else:
                conditioning_inputs.append(self.input_proj_robot_state(qpos))
            if self.roi_state_dim > 0:
                conditioning_inputs.append(self.input_proj_roi_state(roi_state))
            # fold camera dimension into width dimension
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)
            hs = self.transformer(
                src,
                None,
                self.query_embed.weight,
                pos,
                conditioning_inputs=conditioning_inputs,
                additional_pos_embed=self.additional_pos_embed.weight,
            )[0]
        else:
            qpos = self.input_proj_robot_state(qpos)
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight)[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)
        force_hat = self.force_head(hs) if self.force_head is not None else None
        contact_hat = self.contact_head(hs) if self.contact_head is not None else None
        if force_hat is not None or contact_hat is not None:
            return a_hat, is_pad_hat, [mu, logvar], force_hat, contact_hat
        return a_hat, is_pad_hat, [mu, logvar]



class CNNMLP(nn.Module):
    def __init__(self, backbones, state_dim, camera_names):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.camera_names = camera_names
        self.action_head = nn.Linear(1000, state_dim) # TODO add more
        if backbones is not None:
            self.backbones = nn.ModuleList(backbones)
            backbone_down_projs = []
            for backbone in backbones:
                down_proj = nn.Sequential(
                    nn.Conv2d(backbone.num_channels, 128, kernel_size=5),
                    nn.Conv2d(128, 64, kernel_size=5),
                    nn.Conv2d(64, 32, kernel_size=5)
                )
                backbone_down_projs.append(down_proj)
            self.backbone_down_projs = nn.ModuleList(backbone_down_projs)

            mlp_in_dim = 768 * len(backbones) + 7
            self.mlp = mlp(input_dim=mlp_in_dim, hidden_dim=1024, output_dim=7, hidden_depth=2)
        else:
            raise NotImplementedError

    def forward(self, qpos, image, env_state, actions=None):
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        # Image observation features and position embeddings
        all_cam_features = []
        for cam_id, cam_name in enumerate(self.camera_names):
            features, pos = self.backbones[cam_id](image[:, cam_id])
            features = features[0] # take the last layer feature
            pos = pos[0] # not used
            all_cam_features.append(self.backbone_down_projs[cam_id](features))
        # flatten everything
        flattened_features = []
        for cam_feature in all_cam_features:
            flattened_features.append(cam_feature.reshape([bs, -1]))
        flattened_features = torch.cat(flattened_features, axis=1) # 768 each
        features = torch.cat([flattened_features, qpos], axis=1) # qpos: 14
        a_hat = self.mlp(features)
        return a_hat


def mlp(input_dim, hidden_dim, output_dim, hidden_depth):
    if hidden_depth == 0:
        mods = [nn.Linear(input_dim, output_dim)]
    else:
        mods = [nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True)]
        for i in range(hidden_depth - 1):
            mods += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
        mods.append(nn.Linear(hidden_dim, output_dim))
    trunk = nn.Sequential(*mods)
    return trunk


def build_encoder(args):
    d_model = args.hidden_dim # 256
    dropout = args.dropout # 0.1
    nhead = args.nheads # 8
    dim_feedforward = args.dim_feedforward # 2048
    num_encoder_layers = args.enc_layers # 4 # TODO shared with VAE decoder
    normalize_before = args.pre_norm # False
    activation = "relu"

    encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                            dropout, activation, normalize_before)
    encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
    encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

    return encoder


def build(args):
    qpos_dim = getattr(args, "qpos_dim", 10)
    action_dim = getattr(args, "action_dim", qpos_dim)
    roi_state_dim = getattr(args, "roi_state_dim", 0)
    state_token_dims = getattr(args, "state_token_dims", None)
    force_aux_dim = getattr(args, "force_aux_dim", 0)
    contact_aux_dim = getattr(args, "contact_aux_dim", 0)
    camera_backbone_ids = getattr(
        args,
        "camera_backbone_ids",
        list(range(len(args.camera_names))),
    )
    if len(camera_backbone_ids) != len(args.camera_names):
        raise ValueError("camera_backbone_ids must match camera_names")
    expected_ids = set(range(max(camera_backbone_ids) + 1)) if camera_backbone_ids else set()
    if set(camera_backbone_ids) != expected_ids:
        raise ValueError("camera_backbone_ids must be contiguous and start at zero")

    # From state
    # backbone = None # from state for now, no need for conv nets
    # From image
    backbones = []
    # backbone = build_backbone(args)
    # backbones.append(backbone)
    for _ in range(len(expected_ids)):
        backbone = build_backbone(args)
        backbones.append(backbone)

    transformer = build_transformer(args)

    encoder = build_encoder(args)

    model = DETRVAE(
        backbones,
        transformer,
        encoder,
        qpos_dim=qpos_dim,
        action_dim=action_dim,
        roi_state_dim=roi_state_dim,
        num_queries=args.num_queries,
        camera_names=args.camera_names,
        camera_backbone_ids=camera_backbone_ids,
        state_token_dims=state_token_dims,
        force_aux_dim=force_aux_dim,
        contact_aux_dim=contact_aux_dim,
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters/1e6,))

    return model

def build_cnnmlp(args):
    # state_dim = 14 # TODO hardcode
    state_dim = 10
    # From state
    # backbone = None # from state for now, no need for conv nets
    # From image
    backbones = []
    for _ in args.camera_names:
        backbone = build_backbone(args)
        backbones.append(backbone)

    model = CNNMLP(
        backbones,
        state_dim=state_dim,
        camera_names=args.camera_names,
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters/1e6,))

    return model
