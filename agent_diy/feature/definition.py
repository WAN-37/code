#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Data definitions, GAE computation for Gorge Chase DIY.
峡谷追猎 DIY 数据类定义与 GAE 计算。
"""


import numpy as np
from common_python.utils.common_func import create_cls
from agent_diy.conf.conf import Config


# ObsData: feature=114D vector, legal_action=16D mask / 特征向量与合法动作掩码
ObsData = create_cls("ObsData", feature=None, legal_action=None)

# ActData: action, d_action(greedy), prob, value / 动作、贪心动作、概率、价值
ActData = create_cls("ActData", action=None, d_action=None, prob=None, value=None)

# SampleData: single-frame sample with int dims / 单帧样本（整数表示维度）
SampleData = create_cls(
    "SampleData",
    obs=Config.DIM_OF_OBSERVATION,       # 114
    legal_action=Config.ACTION_NUM,      # 16
    act=1,                               # 动作（标量）
    reward=Config.VALUE_NUM,             # 奖励
    reward_sum=Config.VALUE_NUM,         # GAE 回报
    done=1,                              # 是否结束
    value=Config.VALUE_NUM,              # 价值估计
    next_value=Config.VALUE_NUM,         # 下一步价值
    advantage=Config.VALUE_NUM,          # 优势函数
    prob=Config.ACTION_NUM,              # 动作概率分布 (16)
)


def reward_shaping(frame_no, score, terminated, truncated, remain_info, _remain_info, obs, _obs):
    """Reward shaping delegated to Preprocessor inside observation_process.

    奖励塑形已在 Preprocessor.feature_process 内完成，此处为框架兼容保留。
    """
    pass


def sample_process(list_sample_data):
    """Fill next_value and compute GAE advantage.

    填充 next_value 并使用 GAE 计算优势函数。
    """
    for i in range(len(list_sample_data) - 1):
        list_sample_data[i].next_value = list_sample_data[i + 1].value

    _calc_gae(list_sample_data)
    return list_sample_data


def _calc_gae(list_sample_data):
    """Compute GAE (Generalized Advantage Estimation).

    计算广义优势估计（GAE）。
    """
    gae = 0.0
    gamma = Config.GAMMA
    lamda = Config.LAMDA
    for sample in reversed(list_sample_data):
        delta = -sample.value + sample.reward + gamma * sample.next_value
        gae = gae * gamma * lamda + delta
        sample.advantage = gae
        sample.reward_sum = gae + sample.value
