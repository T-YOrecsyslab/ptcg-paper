# -*- coding: utf-8 -*-
"""
学習曲線データの抽出と可視化
論文用図表生成スクリプト
"""
import re
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# 日本語フォント設定（利用可能な場合）
try:
    plt.rcParams['font.family'] = 'DejaVu Sans'
except:
    pass

def extract_training_data(log_file):
    """ログファイルから学習データを抽出"""
    data = []
    pattern = r'\[step (\d+)\] games=(\d+) loss=([\d.]+) \(v=([\d.]+) p=([\d.]+) r=([\d.]+)\)'

    try:
        with open(log_file, 'r') as f:
            for line in f:
                match = re.search(pattern, line)
                if match:
                    data.append({
                        'step': int(match.group(1)),
                        'games': int(match.group(2)),
                        'loss': float(match.group(3)),
                        'value_loss': float(match.group(4)),
                        'policy_loss': float(match.group(5)),
                        'reward_loss': float(match.group(6)),
                    })
    except Exception as e:
        print(f"Error reading {log_file}: {e}")

    return pd.DataFrame(data)

def plot_learning_curves(data_dict, output_path):
    """学習曲線をプロット"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    colors = plt.cm.tab10.colors

    # Total Loss
    ax = axes[0, 0]
    for i, (name, df) in enumerate(data_dict.items()):
        if len(df) > 0:
            ax.plot(df['step'], df['loss'], label=name, color=colors[i % len(colors)], alpha=0.8)
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Total Loss')
    ax.set_title('Total Loss over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Policy Loss
    ax = axes[0, 1]
    for i, (name, df) in enumerate(data_dict.items()):
        if len(df) > 0:
            ax.plot(df['step'], df['policy_loss'], label=name, color=colors[i % len(colors)], alpha=0.8)
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Policy Loss')
    ax.set_title('Policy Loss over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Value Loss
    ax = axes[1, 0]
    for i, (name, df) in enumerate(data_dict.items()):
        if len(df) > 0:
            ax.plot(df['step'], df['value_loss'], label=name, color=colors[i % len(colors)], alpha=0.8)
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Value Loss')
    ax.set_title('Value Loss over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Games vs Steps
    ax = axes[1, 1]
    for i, (name, df) in enumerate(data_dict.items()):
        if len(df) > 0:
            ax.plot(df['step'], df['games'], label=name, color=colors[i % len(colors)], alpha=0.8)
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Self-Play Games')
    ax.set_title('Self-Play Games over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def main():
    # ログファイルのパターン
    log_files = {
        'Phase 1': 'logs/train_phase1_fixed.log',
        'Phase 2a': 'logs/train_phase2a_fixed.log',
        'Phase 2b': 'logs/train_phase2b.log',
        'Phase 2c': 'logs/train_phase2c.log',
    }

    # データ抽出
    data_dict = {}
    for name, path in log_files.items():
        if os.path.exists(path):
            df = extract_training_data(path)
            if len(df) > 0:
                data_dict[name] = df
                print(f"{name}: {len(df)} data points, steps {df['step'].min()}-{df['step'].max()}")

    if not data_dict:
        print("No training data found!")
        return

    # 学習曲線プロット
    os.makedirs('paper/figures', exist_ok=True)
    plot_learning_curves(data_dict, 'paper/figures/learning_curves.png')

    # CSVエクスポート（論文用）
    for name, df in data_dict.items():
        csv_path = f'paper/figures/{name.replace(" ", "_").lower()}_data.csv'
        df.to_csv(csv_path, index=False)
        print(f"Exported: {csv_path}")

    # サマリー統計
    print("\n=== Training Summary ===")
    for name, df in data_dict.items():
        print(f"\n{name}:")
        print(f"  Total steps: {df['step'].max()}")
        print(f"  Total games: {df['games'].max()}")
        print(f"  Final loss: {df['loss'].iloc[-1]:.4f}")
        print(f"  Final policy loss: {df['policy_loss'].iloc[-1]:.4f}")

if __name__ == "__main__":
    main()
