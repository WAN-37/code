#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Neural network model for Gorge Chase DIY.
峡谷追猎 DIY 神经网络模型。

Architecture: 114 → 256 → 128 → 64 → (Actor 16 / Critic 1)
"""


import torch
import numpy as np
from torch import nn
import torch.nn.functional as F

from agent_diy.conf.conf import Config


def make_fc_layer(in_features, out_features):
    """Create a linear layer with orthogonal initialization.

    创建正交初始化的线性层。
    """
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight.data)
    nn.init.zeros_(fc.bias.data)
    return fc


class Model(nn.Module):
    """Deeper MLP backbone + Actor/Critic dual heads.

    更深 MLP 骨干 + Actor/Critic 双头。
    114 → 256 → ReLU → 128 → ReLU → 64 → ReLU → heads
    """

    def __init__(self, device=None):
        super().__init__()
        self.model_name = "gorge_chase_diy"
        self.device = device

        input_dim = Config.DIM_OF_OBSERVATION   # 114
        action_num = Config.ACTION_NUM           # 16
        value_num = Config.VALUE_NUM             # 1

        # Shared backbone / 共享骨干网络（更深）
        self.backbone = nn.Sequential(
            make_fc_layer(input_dim, 256),
            nn.ReLU(),
            make_fc_layer(256, 128),
            nn.ReLU(),
            make_fc_layer(128, 64),
            nn.ReLU(),
        )

        # Actor head / 策略头 (16 actions)
        self.actor_head = make_fc_layer(64, action_num)

        # Critic head / 价值头 (1 value)
        self.critic_head = make_fc_layer(64, value_num)

    def forward(self, obs, inference=False):
        hidden = self.backbone(obs)
        logits = self.actor_head(hidden)
        value = self.critic_head(hidden)
        return logits, value

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()
