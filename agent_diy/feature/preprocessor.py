#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Enhanced feature preprocessor and reward design for Gorge Chase DIY.
峡谷追猎 DIY 增强特征预处理与奖励设计。

Improvements over PPO baseline:
  - 16-action space (8 move + 8 flash)
  - Treasure proximity & collection features (nearest 3 uncollected)
  - Buff proximity features (nearest available)
  - 8×8 local map (vs 4×4 baseline)
  - Rich reward: treasure proximity, collection bonus, flash escape, buff pickup, danger penalty
"""

import numpy as np

MAP_SIZE = 128.0
MAX_MONSTER_SPEED = 5.0
MAX_FLASH_CD = 2000.0
MAX_BUFF_DURATION = 50.0
MAX_DIST = MAP_SIZE * 1.414


def _norm(v, v_max, v_min=0.0):
    """Normalize value to [0, 1]."""
    v = float(np.clip(v, v_min, v_max))
    return (v - v_min) / (v_max - v_min) if (v_max - v_min) > 1e-6 else 0.0


class Preprocessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step_no = 0
        self.max_step = 1000
        self.last_min_monster_dist_norm = 0.5
        self.last_min_treasure_dist_norm = 1.0
        self.last_treasures_collected = 0
        self.last_flash_count = 0
        self.last_has_buff = False
        self.total_treasures = 10

    def feature_process(self, env_obs, last_action):
        """Process env_obs into (feature_114D, legal_action_16D, reward).

        将 env_obs 转换为 114 维特征向量、16 维合法动作掩码和即时奖励。
        """
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        env_info = observation["env_info"]
        map_info = observation["map_info"]
        legal_act_raw = observation["legal_action"]

        self.step_no = observation["step_no"]
        self.max_step = env_info.get("max_step", 1000)

        hero = frame_state["heroes"]
        hero_pos = hero["pos"]
        hero_x = float(hero_pos["x"])
        hero_z = float(hero_pos["z"])

        # ============================================================
        # 1. Hero features (5D)
        # ============================================================
        hero_x_norm = _norm(hero_x, MAP_SIZE)
        hero_z_norm = _norm(hero_z, MAP_SIZE)
        flash_cd_norm = _norm(hero.get("flash_cooldown", 0), MAX_FLASH_CD)
        buff_remain = float(hero.get("buff_remaining_time", 0))
        buff_remain_norm = _norm(buff_remain, MAX_BUFF_DURATION)
        has_buff = 1.0 if buff_remain > 0 else 0.0

        hero_feat = np.array(
            [hero_x_norm, hero_z_norm, flash_cd_norm, buff_remain_norm, has_buff],
            dtype=np.float32,
        )

        # ============================================================
        # 2. Monster features (5D × 2)
        # ============================================================
        monsters = frame_state.get("monsters", [])
        monster_feats = []
        monster_dists_norm = []

        for i in range(2):
            if i < len(monsters):
                m = monsters[i]
                is_in_view = float(m.get("is_in_view", 0))
                m_pos = m["pos"]
                if is_in_view:
                    mx, mz = float(m_pos["x"]), float(m_pos["z"])
                    rel_x = np.clip((mx - hero_x) / MAP_SIZE, -1.0, 1.0)
                    rel_z = np.clip((mz - hero_z) / MAP_SIZE, -1.0, 1.0)
                    speed_norm = _norm(m.get("speed", 1), MAX_MONSTER_SPEED)
                    raw_dist = np.sqrt((hero_x - mx) ** 2 + (hero_z - mz) ** 2)
                    dist_norm = _norm(raw_dist, MAX_DIST)
                    monster_dists_norm.append(dist_norm)
                else:
                    rel_x, rel_z, speed_norm, dist_norm = 0.0, 0.0, 0.0, 1.0

                monster_feats.append(
                    np.array([is_in_view, rel_x, rel_z, speed_norm, dist_norm], dtype=np.float32)
                )
            else:
                monster_feats.append(np.zeros(5, dtype=np.float32))

        # ============================================================
        # 3. Treasure features (4D × 3 nearest uncollected)
        # ============================================================
        organs = frame_state.get("organs", [])
        uncollected_treasures = []
        available_buffs = []

        for organ in organs:
            try:
                organ_type = int(organ.get("type", -1))
                organ_status = int(organ.get("status", 1))
                organ_pos = organ.get("pos", {})
                ox = float(organ_pos.get("x", 0))
                oz = float(organ_pos.get("z", 0))
                dist = np.sqrt((hero_x - ox) ** 2 + (hero_z - oz) ** 2)
                if organ_type == 0 and organ_status == 0:
                    uncollected_treasures.append((dist, ox, oz))
                elif organ_type == 1 and organ_status == 0:
                    available_buffs.append((dist, ox, oz))
            except (TypeError, ValueError, KeyError):
                continue

        uncollected_treasures.sort(key=lambda t: t[0])
        available_buffs.sort(key=lambda t: t[0])

        treasure_feats = []
        for i in range(3):
            if i < len(uncollected_treasures):
                d, tx, tz = uncollected_treasures[i]
                rel_x = np.clip((tx - hero_x) / MAP_SIZE, -1.0, 1.0)
                rel_z = np.clip((tz - hero_z) / MAP_SIZE, -1.0, 1.0)
                dist_norm = _norm(d, MAX_DIST)
                treasure_feats.append(
                    np.array([1.0, rel_x, rel_z, dist_norm], dtype=np.float32)
                )
            else:
                treasure_feats.append(np.zeros(4, dtype=np.float32))

        # ============================================================
        # 4. Buff features (4D nearest available)
        # ============================================================
        if len(available_buffs) > 0:
            d, bx, bz = available_buffs[0]
            buff_feat = np.array(
                [
                    1.0,
                    np.clip((bx - hero_x) / MAP_SIZE, -1.0, 1.0),
                    np.clip((bz - hero_z) / MAP_SIZE, -1.0, 1.0),
                    _norm(d, MAX_DIST),
                ],
                dtype=np.float32,
            )
        else:
            buff_feat = np.zeros(4, dtype=np.float32)

        # ============================================================
        # 5. Local map features (64D = 8×8 grid)
        # ============================================================
        map_feat = np.zeros(64, dtype=np.float32)
        if map_info is not None and len(map_info) >= 9:
            center = len(map_info) // 2
            flat_idx = 0
            for row in range(center - 4, center + 4):
                for col in range(center - 4, center + 4):
                    if 0 <= row < len(map_info) and 0 <= col < len(map_info[0]):
                        map_feat[flat_idx] = float(map_info[row][col] != 0)
                    flat_idx += 1

        # ============================================================
        # 6. Legal action mask (16D = 8 move + 8 flash)
        # ============================================================
        legal_action = [1] * 16
        if isinstance(legal_act_raw, list) and legal_act_raw:
            if isinstance(legal_act_raw[0], bool):
                legal_action = [0] * 16
                for j in range(min(16, len(legal_act_raw))):
                    legal_action[j] = int(legal_act_raw[j])
            else:
                valid_set = {int(a) for a in legal_act_raw if 0 <= int(a) < 16}
                legal_action = [1 if j in valid_set else 0 for j in range(16)]

        if sum(legal_action) == 0:
            legal_action = [1] * 16

        # ============================================================
        # 7. Progress features (3D)
        # ============================================================
        step_norm = _norm(self.step_no, self.max_step)
        cur_treasures = int(env_info.get("treasures_collected", 0))
        treasures_ratio = cur_treasures / max(self.total_treasures, 1)
        cur_min_dist_norm = min(monster_dists_norm) if monster_dists_norm else 1.0
        danger_level = 1.0 - cur_min_dist_norm

        progress_feat = np.array(
            [step_norm, treasures_ratio, danger_level], dtype=np.float32
        )

        # ============================================================
        # Concatenate all features → 114D
        # ============================================================
        feature = np.concatenate(
            [
                hero_feat,          # 5D
                monster_feats[0],   # 5D
                monster_feats[1],   # 5D
                treasure_feats[0],  # 4D
                treasure_feats[1],  # 4D
                treasure_feats[2],  # 4D
                buff_feat,          # 4D
                map_feat,           # 64D
                np.array(legal_action, dtype=np.float32),  # 16D
                progress_feat,      # 3D
            ]
        )  # total = 114

        # ============================================================
        # REWARD SHAPING
        # ============================================================
        cur_min_monster_dist_norm = min(monster_dists_norm) if monster_dists_norm else 1.0
        cur_min_treasure_dist_norm = (
            _norm(uncollected_treasures[0][0], MAX_DIST) if uncollected_treasures else 1.0
        )
        cur_flash_count = int(env_info.get("flash_count", 0))
        cur_has_buff = buff_remain > 0

        # (a) Base survival reward / 基础存活奖励
        survive_reward = 0.01

        # (b) Monster distance shaping (stronger) / 怪物距离塑形（加强）
        monster_dist_shaping = 0.15 * (cur_min_monster_dist_norm - self.last_min_monster_dist_norm)

        # (c) Treasure proximity shaping / 宝箱接近奖励
        treasure_proximity = 0.05 * (self.last_min_treasure_dist_norm - cur_min_treasure_dist_norm)

        # (d) Treasure collection bonus / 宝箱收集奖励
        delta_treasures = cur_treasures - self.last_treasures_collected
        treasure_collect_reward = 3.0 * max(delta_treasures, 0)

        # (e) Flash escape reward / 闪现逃脱奖励
        flash_escape_reward = 0.0
        if cur_flash_count > self.last_flash_count:
            dist_gain = cur_min_monster_dist_norm - self.last_min_monster_dist_norm
            if dist_gain > 0.02:
                flash_escape_reward = 0.5

        # (f) Buff pickup reward / 拾取加速奖励
        buff_pickup_reward = 0.3 if (cur_has_buff and not self.last_has_buff) else 0.0

        # (g) Danger proximity penalty / 危险接近惩罚
        danger_penalty = -0.05 if cur_min_monster_dist_norm < 0.03 else 0.0

        reward_total = (
            survive_reward
            + monster_dist_shaping
            + treasure_proximity
            + treasure_collect_reward
            + flash_escape_reward
            + buff_pickup_reward
            + danger_penalty
        )

        # Update tracking state / 更新跟踪状态
        self.last_min_monster_dist_norm = cur_min_monster_dist_norm
        self.last_min_treasure_dist_norm = cur_min_treasure_dist_norm
        self.last_treasures_collected = cur_treasures
        self.last_flash_count = cur_flash_count
        self.last_has_buff = cur_has_buff

        reward = [reward_total]

        return feature, legal_action, reward
