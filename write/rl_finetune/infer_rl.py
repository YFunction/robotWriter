"""
RL 推理脚本：用训练好的 SAC 模型精调笔画轨迹

用法:
    python infer_rl.py --model ./result/models/demo/checkpoint_epoch3.pth \
                       --image ./data/mydata/test_data/0.png \
                       --skel ./data/mydata/test_data/0.npy \
                       --tool brush \
                       --tool-property ./tool_property/brush.json \
                       --output ./result/inference/

输出:
    output_dir/
    └── {img_id}_{step}.npy   ← 精调后的笔画轨迹
"""

import argparse
import os
import json
import numpy as np
import torch

import gymnasium as gym
import Callienv.envs.tools as tools
from Callienv.envs import skel_utils

from tianshou.policy import SACPolicy
from tianshou.data import Collector
from tianshou.utils.net.continuous import ActorProb, Critic
from MLP.model import My_MLP


def load_policy(model_path, observe_dim, action_dim, device='cpu'):
    """重建 SAC 策略并加载权重"""
    # 网络参数（与训练时一致）
    actor_hidden = (128, 256)
    critic_hidden = (128, 256, 256)
    mu_std_net = (64,)

    actor_net = My_MLP(observe_dim, hidden_sizes=actor_hidden, device=device,
                       learn_fourier=False, sigma=0.1, train_B=True,
                       fourier_dim=256, concatenate_fourier=True).to(device)
    critic_net = My_MLP(observe_dim, action_dim, hidden_sizes=critic_hidden,
                        concat=True, device=device, learn_fourier=False,
                        sigma=0.1, train_B=True, fourier_dim=256,
                        concatenate_fourier=True).to(device)

    actor = ActorProb(actor_net, action_dim, mu_std_net, device=device).to(device)
    critic_1 = Critic(critic_net, device=device).to(device)
    critic_2 = Critic(critic_net, device=device).to(device)

    actor_optim = torch.optim.Adam(actor.parameters(), lr=3e-5)
    critic1_optim = torch.optim.Adam(critic_1.parameters(), lr=1e-4)
    critic2_optim = torch.optim.Adam(critic_2.parameters(), lr=1e-4)

    alpha = (0.0, torch.zeros(1, requires_grad=True, device=device),
             torch.optim.Adam([torch.zeros(1, requires_grad=True, device=device)], lr=1e-4))

    policy = SACPolicy(actor, actor_optim, critic_1, critic1_optim,
                       critic_2, critic2_optim, tau=0.005, gamma=0.9, alpha=alpha)

    ckpt = torch.load(model_path, map_location=device)
    policy.load_state_dict(ckpt)
    policy.eval()
    print(f"Loaded model from: {model_path}")
    return policy


def prepare_temp_data(image_path, skel_path, temp_dir):
    """准备单张图片的临时数据目录"""
    os.makedirs(temp_dir, exist_ok=True)
    # 只放一张图片
    from PIL import Image
    img = Image.open(image_path).convert('L').resize((256, 256), Image.LANCZOS)
    img.save(os.path.join(temp_dir, '0.png'))

    # 复制 .npy
    import shutil
    shutil.copy(skel_path, os.path.join(temp_dir, '0.npy'))
    return temp_dir


def main():
    parser = argparse.ArgumentParser(description="RL 精调推理")
    parser.add_argument('--model', '-m', type=str, required=True,
                        help='训练好的 .pth 模型路径')
    parser.add_argument('--image', '-i', type=str, required=True,
                        help='输入图片 .png')
    parser.add_argument('--skel', '-s', type=str, required=True,
                        help='粗轨迹 .npy')
    parser.add_argument('--tool', type=str, default='brush',
                        choices=['brush', 'ellipse', 'marker'])
    parser.add_argument('--tool-property', type=str,
                        default='./tool_property/brush.json')
    parser.add_argument('--output', '-o', type=str,
                        default='./result/inference/')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    device = args.device
    os.makedirs(args.output, exist_ok=True)

    # ---- 加载工具 ----
    with open(args.tool_property) as f:
        tp = json.load(f)
    if args.tool == 'brush':
        tool = tools.Writing_Brush(tp["r_min"], tp["r_max"],
                                   tp["l_min"], tp["l_max"],
                                   tp["theta_min"], tp["theta_max"],
                                   tp["theta_step"])
    elif args.tool == 'ellipse':
        tool = tools.Ellipse(tp["r_min"], tp["r_max"],
                             tp["l_min"], tp["l_max"],
                             tp["theta_min"], tp["theta_max"],
                             tp["theta_step"])
    else:
        tool = tools.Chisel_Tip_Marker(tp["r_min"], tp["r_max"],
                                       tp["l_min"], tp["l_max"],
                                       tp["theta_min"], tp["theta_max"],
                                       tp["theta_step"])

    # ---- 临时数据目录（让 env 只加载这一张图） ----
    temp_dir = os.path.join(args.output, '_temp')
    prepare_temp_data(args.image, args.skel, temp_dir)

    # ---- 创建环境 ----
    env = gym.make('CalliEnv-v0', tool=tool,
                   folder_path=temp_dir + '/',
                   env_num=1, env_rank=(0, 1),
                   render_mode='rgb_array',
                   output_path=args.output + '/',
                   visualize_path=None,
                   image_iter=10, start_update=1, update=1,
                   ema_gamma=0.9, seed=42)

    observe_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # ---- 加载策略 ----
    policy = load_policy(args.model, observe_dim, action_dim, device)

    # ---- 推理 ----
    print(f"\nRunning inference on: {args.image}")
    print(f"  Observation dim: {observe_dim}, Action dim: {action_dim}")

    collector = Collector(policy, env)
    result = collector.collect(n_episode=1, render=None)

    print(f"\nDone! Episode reward: {result['rew']:.2f}, length: {result['len']}")

    # ---- 提取环境中的精调轨迹 ----
    inner_env = env.unwrapped  # 穿透所有 gym wrapper
    refined_skel = inner_env.skel_list.copy()  # (N, 2) RL精调后的骨架
    refined_pt = inner_env.origin_list[0]       # (N, 3) [pen_state, x, y]

    if len(refined_skel) > 0:
        pen_state = refined_pt[:len(refined_skel), 0:1]
        output = np.hstack([pen_state, refined_skel])
    else:
        output = refined_pt

    # 保存
    img_name = os.path.splitext(os.path.basename(args.image))[0]
    out_path = os.path.join(args.output, f'{img_name}_refined.npz')
    np.savez(out_path, trajectories=output, reward=result['rew'])
    print(f"Saved refined trajectory: {out_path}")
    print(f"  Shape: {output.shape}")
    print(f"  First 3 rows:\n{output[:3]}")

    # 清理临时目录
    import shutil
    import time
    shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
