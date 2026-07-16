#!/usr/bin/env python3
"""
自动检测 Phase 2 训练进度脚本（无需TF，纯文件检测）
用法: python check_progress.py
"""

import os
import re
import time

CHECKPOINT_DIR = r"d:\write\outputs\snapshot\new_train_phase_2"
TOTAL_STEPS = 30020

def get_latest_checkpoint():
    """获取最新保存的checkpoint步数"""
    if not os.path.exists(CHECKPOINT_DIR):
        return None, None
    ckpt_file = os.path.join(CHECKPOINT_DIR, "checkpoint")
    if not os.path.exists(ckpt_file):
        return None, None
    
    with open(ckpt_file, "r") as f:
        for line in f:
            m = re.search(r'p2s-(\d+)', line)
            if m:
                step = int(m.group(1))
                index_file = os.path.join(CHECKPOINT_DIR, f"p2s-{step}.index")
                mtime = os.path.getmtime(index_file) if os.path.exists(index_file) else 0
                return step, mtime
    return None, None

def get_running_step_from_terminal():
    """从标准输出日志解析最新步数"""
    log_file = r"d:\write\seq_extract\output_2.log"
    steps = []
    if os.path.exists(log_file):
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = re.search(r'step: (\d+),.*?cost: ([\d.]+)', line)
                if m:
                    steps.append((int(m.group(1)), float(m.group(2))))
    return steps

def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.0f}秒"
    elif seconds < 3600:
        return f"{seconds/60:.0f}分"
    else:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        return f"{h}小时{m}分"

def main():
    print("=" * 55)
    print("  CalliRewrite Phase 2 训练状态")
    print("=" * 55)

    # 从 checkpoint 获取
    ckpt_step, ckpt_mtime = get_latest_checkpoint()
    
    # 从日志获取
    log_steps = get_running_step_from_terminal()
    
    current_step = ckpt_step or 0
    if log_steps:
        current_step = max(current_step, log_steps[-1][0])

    if current_step == 0:
        print("\n  ⚠️  未检测到训练数据")
        return

    # 基本信息
    pct = current_step / TOTAL_STEPS * 100
    bar_len = 30
    filled = int(bar_len * current_step / TOTAL_STEPS)
    bar = "█" * filled + "░" * (bar_len - filled)

    print(f"\n  📊 进度:  [{bar}] {pct:.1f}%")
    print(f"  🔢 步数:  {current_step} / {TOTAL_STEPS}")

    # 最新 loss
    if log_steps:
        last_step, last_cost = log_steps[-1]
        print(f"  📉 Loss:  {last_cost:.4f} (step {last_step})")

    # checkpoint 信息
    if ckpt_step and ckpt_mtime:
        age = time.time() - ckpt_mtime
        print(f"\n  💾 上次保存: step {ckpt_step} ({format_time(age)}前)")

    # 速率估算 (基于历史: ~576步/小时)
    rate = 576
    remaining = TOTAL_STEPS - current_step
    eta_hours = remaining / rate
    
    print(f"\n  ⏳ 剩余:    {remaining} 步")
    print(f"  ⏱️  预计:    {format_time(max(0, eta_hours * 3600))}")

    if remaining > 0:
        print(f"\n  💡 实时: Get-Content ..\\seq_extract\\output_2.log -Tail 3")
    
    print(f"\n{'=' * 55}")

if __name__ == "__main__":
    main()

