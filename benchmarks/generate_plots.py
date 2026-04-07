import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def generate_performance_plots():
    df = pd.read_csv('results.csv')
    
    filters = df['Filter'].unique()
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Performance Comparison - CUDA Image Filters', fontsize=16, fontweight='bold')
    
    ax1 = axes[0, 0]
    x = np.arange(len(filters))
    width = 0.25
    
    cpu_times = [df[df['Filter'] == f]['CPU Time (ms)'].mean() for f in filters]
    gpu_times = [df[df['Filter'] == f]['GPU Time (ms)'].mean() for f in filters]
    gpu_opt_times = [df[df['Filter'] == f]['GPU Opt Time (ms)'].mean() for f in filters]
    
    ax1.bar(x - width, cpu_times, width, label='CPU', color='#e74c3c')
    ax1.bar(x, gpu_times, width, label='GPU', color='#3498db')
    ax1.bar(x + width, gpu_opt_times, width, label='GPU Optimized', color='#2ecc71')
    
    ax1.set_xlabel('Filter Type', fontweight='bold')
    ax1.set_ylabel('Execution Time (ms)', fontweight='bold')
    ax1.set_title('Execution Time Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(filters, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    ax2 = axes[0, 1]
    speedup_gpu = [df[df['Filter'] == f]['Speedup GPU'].mean() for f in filters]
    speedup_opt = [df[df['Filter'] == f]['Speedup GPU Opt'].mean() for f in filters]
    
    ax2.bar(x - width/2, speedup_gpu, width, label='GPU vs CPU', color='#3498db')
    ax2.bar(x + width/2, speedup_opt, width, label='GPU Opt vs CPU', color='#2ecc71')
    
    ax2.set_xlabel('Filter Type', fontweight='bold')
    ax2.set_ylabel('Speedup Factor', fontweight='bold')
    ax2.set_title('Speedup Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels(filters, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    ax2.axhline(y=1, color='r', linestyle='--', alpha=0.5, label='Baseline')
    
    ax3 = axes[1, 0]
    image_sizes = df['Image Size'].unique()
    for filter_name in filters:
        filter_data = df[df['Filter'] == filter_name]
        times = []
        for size in image_sizes:
            size_data = filter_data[filter_data['Image Size'] == size]
            if not size_data.empty:
                times.append(size_data['GPU Opt Time (ms)'].values[0])
            else:
                times.append(0)
        ax3.plot(range(len(image_sizes)), times, marker='o', label=filter_name, linewidth=2)
    
    ax3.set_xlabel('Image Size', fontweight='bold')
    ax3.set_ylabel('GPU Optimized Time (ms)', fontweight='bold')
    ax3.set_title('Performance vs Image Size')
    ax3.set_xticks(range(len(image_sizes)))
    ax3.set_xticklabels(image_sizes, rotation=45, ha='right')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    ax4 = axes[1, 1]
    optimization_gain = []
    for f in filters:
        filter_data = df[df['Filter'] == f]
        gpu_time = filter_data['GPU Time (ms)'].mean()
        gpu_opt_time = filter_data['GPU Opt Time (ms)'].mean()
        gain = ((gpu_time - gpu_opt_time) / gpu_time) * 100
        optimization_gain.append(gain)
    
    colors = ['#2ecc71' if g > 0 else '#e74c3c' for g in optimization_gain]
    ax4.bar(filters, optimization_gain, color=colors)
    ax4.set_xlabel('Filter Type', fontweight='bold')
    ax4.set_ylabel('Performance Gain (%)', fontweight='bold')
    ax4.set_title('Optimization Impact (Shared Memory)')
    ax4.set_xticklabels(filters, rotation=45, ha='right')
    ax4.grid(axis='y', alpha=0.3)
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('performance_analysis.png', dpi=300, bbox_inches='tight')
    print("Performance plots saved to performance_analysis.png")
    
    summary_stats = df.groupby('Filter').agg({
        'CPU Time (ms)': 'mean',
        'GPU Time (ms)': 'mean',
        'GPU Opt Time (ms)': 'mean',
        'Speedup GPU': 'mean',
        'Speedup GPU Opt': 'mean'
    }).round(2)
    
    print("\n=== Summary Statistics ===")
    print(summary_stats)
    
    summary_stats.to_csv('summary_statistics.csv')
    print("\nSummary statistics saved to summary_statistics.csv")

if __name__ == '__main__':
    generate_performance_plots()
