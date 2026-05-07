#!/usr/bin/env python3
"""
Class Balance Analysis and Visualization Tool

This script analyzes the distribution of class labels in the training and test datasets
and provides visualizations to help understand class balance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.utils.class_weight import compute_class_weight
import argparse
import os

def load_and_analyze_data(train_path, test_path=None):
    """
    Load training and test data and analyze class distribution.
    
    Args:
        train_path (str): Path to training CSV file
        test_path (str): Path to test CSV file (optional)
    
    Returns:
        dict: Analysis results containing class distributions and statistics
    """
    print(f"Loading training data from: {train_path}")
    train_df = pd.read_csv(train_path)
    
    results = {
        'train_df': train_df,
        'test_df': None
    }
    
    if test_path and os.path.exists(test_path):
        print(f"Loading test data from: {test_path}")
        test_df = pd.read_csv(test_path)
        results['test_df'] = test_df
    
    return results

def analyze_class_distribution(df, dataset_name="Dataset"):
    """
    Analyze class distribution in a dataset.
    
    Args:
        df (pd.DataFrame): Dataset to analyze
        dataset_name (str): Name for display purposes
    
    Returns:
        dict: Class distribution statistics
    """
    if 'fm_label' not in df.columns:
        raise ValueError("Column 'fm_label' not found in dataset")
    
    class_counts = df['fm_label'].value_counts().sort_index()
    total_samples = len(df)
    
    print(f"\n=== {dataset_name} Class Distribution ===")
    print(f"Total samples: {total_samples:,}")
    print(f"Number of unique classes: {len(class_counts)}")
    
    class_stats = {}
    for class_label, count in class_counts.items():
        percentage = (count / total_samples) * 100
        print(f"Class {class_label}: {count:,} samples ({percentage:.2f}%)")
        class_stats[class_label] = {
            'count': count,
            'percentage': percentage
        }
    
    # Calculate balance metrics
    class_percentages = [stats['percentage'] for stats in class_stats.values()]
    balance_ratio = min(class_percentages) / max(class_percentages) if max(class_percentages) > 0 else 0
    is_balanced = balance_ratio >= 0.8  # Consider balanced if minority class is at least 80% of majority
    
    print(f"Balance ratio (min/max): {balance_ratio:.3f}")
    print(f"Is balanced (>= 0.8): {'Yes' if is_balanced else 'No'}")
    
    # Calculate class weights for imbalanced learning
    unique_classes = sorted(class_counts.index)
    class_weights = compute_class_weight('balanced', classes=np.array(unique_classes), y=df['fm_label'])
    class_weight_dict = dict(zip(unique_classes, class_weights))
    
    print(f"Suggested class weights for balancing:")
    for class_label, weight in class_weight_dict.items():
        print(f"  Class {class_label}: {weight:.3f}")
    
    return {
        'class_counts': class_counts,
        'class_stats': class_stats,
        'total_samples': total_samples,
        'balance_ratio': balance_ratio,
        'is_balanced': is_balanced,
        'class_weights': class_weight_dict,
        'unique_classes': unique_classes
    }

def analyze_class_per_engine(df, dataset_name="Dataset"):
    """
    Analyze class distribution per engine to understand failure mode patterns.
    
    Args:
        df (pd.DataFrame): Dataset to analyze
        dataset_name (str): Name for display purposes
    
    Returns:
        dict: Per-engine class analysis
    """
    print(f"\n=== {dataset_name} Per-Engine Class Analysis ===")
    
    # Get final class label for each engine (failure mode)
    engine_classes = df.groupby('id')['fm_label'].last()
    engine_class_counts = engine_classes.value_counts().sort_index()
    
    total_engines = len(engine_classes)
    print(f"Total engines: {total_engines}")
    
    engine_stats = {}
    for class_label, count in engine_class_counts.items():
        percentage = (count / total_engines) * 100
        print(f"Engines with failure mode {class_label}: {count} ({percentage:.2f}%)")
        engine_stats[class_label] = {
            'engine_count': count,
            'engine_percentage': percentage
        }
    
    return {
        'engine_classes': engine_classes,
        'engine_class_counts': engine_class_counts,
        'engine_stats': engine_stats,
        'total_engines': total_engines
    }

def create_visualizations(train_analysis, test_analysis=None, save_plots=True, output_dir="plots"):
    """
    Create comprehensive visualizations for class balance analysis.
    
    Args:
        train_analysis (dict): Training data analysis results
        test_analysis (dict): Test data analysis results (optional)
        save_plots (bool): Whether to save plots to files
        output_dir (str): Directory to save plots
    """
    if save_plots:
        os.makedirs(output_dir, exist_ok=True)
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create a comprehensive figure with multiple subplots
    if test_analysis:
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Class Balance Analysis: Training and Test Sets', fontsize=16, fontweight='bold')
    else:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Class Balance Analysis: Training Set', fontsize=16, fontweight='bold')
        # Flatten axes for easier indexing
        axes = axes.flatten()
    
    # Plot 1: Training class distribution (bar chart)
    ax1 = axes[0, 0] if test_analysis else axes[0]
    train_counts = train_analysis['class_counts']
    bars1 = ax1.bar(train_counts.index.astype(str), train_counts.values, 
                    color='skyblue', alpha=0.7, edgecolor='navy')
    ax1.set_title('Training Set: Class Distribution', fontweight='bold')
    ax1.set_xlabel('Class Label')
    ax1.set_ylabel('Number of Samples')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}', ha='center', va='bottom')
    
    # Plot 2: Training class distribution (pie chart)
    ax2 = axes[0, 1] if test_analysis else axes[1]
    wedges, texts, autotexts = ax2.pie(train_counts.values, labels=train_counts.index.astype(str), 
                                       autopct='%1.1f%%', startangle=90, colors=['lightcoral', 'lightblue', 'lightgreen', 'lightyellow'])
    ax2.set_title('Training Set: Class Proportions', fontweight='bold')
    
    # Plot 3: Engine-level class distribution (training)
    ax3 = axes[1, 0] if test_analysis else axes[2]
    train_engine_analysis = analyze_class_per_engine(train_analysis['train_df'], "Training")
    engine_counts = train_engine_analysis['engine_class_counts']
    bars3 = ax3.bar(engine_counts.index.astype(str), engine_counts.values, 
                    color='lightgreen', alpha=0.7, edgecolor='darkgreen')
    ax3.set_title('Training Set: Engines by Failure Mode', fontweight='bold')
    ax3.set_xlabel('Failure Mode (Class Label)')
    ax3.set_ylabel('Number of Engines')
    ax3.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars3:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')
    
    if test_analysis:
        # Plot 4: Test class distribution (bar chart)
        ax4 = axes[0, 2]
        test_counts = test_analysis['class_counts']
        bars4 = ax4.bar(test_counts.index.astype(str), test_counts.values, 
                        color='lightcoral', alpha=0.7, edgecolor='darkred')
        ax4.set_title('Test Set: Class Distribution', fontweight='bold')
        ax4.set_xlabel('Class Label')
        ax4.set_ylabel('Number of Samples')
        ax4.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars4:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}', ha='center', va='bottom')
        
        # Plot 5: Test engine-level distribution
        ax5 = axes[1, 1]
        test_engine_analysis = analyze_class_per_engine(test_analysis['test_df'], "Test")
        test_engine_counts = test_engine_analysis['engine_class_counts']
        bars5 = ax5.bar(test_engine_counts.index.astype(str), test_engine_counts.values, 
                        color='orange', alpha=0.7, edgecolor='darkorange')
        ax5.set_title('Test Set: Engines by Failure Mode', fontweight='bold')
        ax5.set_xlabel('Failure Mode (Class Label)')
        ax5.set_ylabel('Number of Engines')
        ax5.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars5:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        
        # Plot 6: Comparison of train vs test distributions
        ax6 = axes[1, 2]
        
        # Prepare data for comparison
        all_classes = sorted(set(train_counts.index) | set(test_counts.index))
        train_percentages = [(train_counts.get(cls, 0) / train_analysis['total_samples']) * 100 for cls in all_classes]
        test_percentages = [(test_counts.get(cls, 0) / test_analysis['total_samples']) * 100 for cls in all_classes]
        
        x = np.arange(len(all_classes))
        width = 0.35
        
        bars_train = ax6.bar(x - width/2, train_percentages, width, label='Training', 
                            color='skyblue', alpha=0.7, edgecolor='navy')
        bars_test = ax6.bar(x + width/2, test_percentages, width, label='Test', 
                           color='lightcoral', alpha=0.7, edgecolor='darkred')
        
        ax6.set_title('Train vs Test: Class Distribution Comparison', fontweight='bold')
        ax6.set_xlabel('Class Label')
        ax6.set_ylabel('Percentage (%)')
        ax6.set_xticks(x)
        ax6.set_xticklabels([str(cls) for cls in all_classes])
        ax6.legend()
        ax6.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars_train, bars_test]:
            for bar in bars:
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
    else:
        # For single dataset, add a balance ratio visualization
        ax4 = axes[3]
        balance_data = [train_analysis['balance_ratio'], 1.0]
        colors = ['red' if train_analysis['balance_ratio'] < 0.8 else 'green', 'lightgray']
        bars4 = ax4.bar(['Current Balance', 'Perfect Balance'], balance_data, 
                        color=colors, alpha=0.7)
        ax4.set_title('Class Balance Ratio', fontweight='bold')
        ax4.set_ylabel('Balance Ratio')
        ax4.set_ylim(0, 1.1)
        ax4.axhline(y=0.8, color='orange', linestyle='--', label='Balance Threshold (0.8)')
        ax4.legend()
        ax4.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars4:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_plots:
        plot_path = os.path.join(output_dir, 'class_balance_analysis.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to: {plot_path}")
    
    plt.show()

def generate_balance_report(train_analysis, test_analysis=None, save_report=True, output_dir="reports"):
    """
    Generate a comprehensive text report of class balance analysis.
    
    Args:
        train_analysis (dict): Training data analysis results
        test_analysis (dict): Test data analysis results (optional)
        save_report (bool): Whether to save report to file
        output_dir (str): Directory to save report
    """
    if save_report:
        os.makedirs(output_dir, exist_ok=True)
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("CLASS BALANCE ANALYSIS REPORT")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    # Training set analysis
    report_lines.append("TRAINING SET ANALYSIS")
    report_lines.append("-" * 40)
    report_lines.append(f"Total samples: {train_analysis['total_samples']:,}")
    report_lines.append(f"Number of classes: {len(train_analysis['unique_classes'])}")
    report_lines.append(f"Class distribution:")
    
    for class_label, stats in train_analysis['class_stats'].items():
        report_lines.append(f"  Class {class_label}: {stats['count']:,} samples ({stats['percentage']:.2f}%)")
    
    report_lines.append(f"Balance ratio: {train_analysis['balance_ratio']:.3f}")
    report_lines.append(f"Is balanced: {'Yes' if train_analysis['is_balanced'] else 'No'}")
    report_lines.append("")
    
    report_lines.append("Recommended class weights for imbalanced learning:")
    for class_label, weight in train_analysis['class_weights'].items():
        report_lines.append(f"  Class {class_label}: {weight:.3f}")
    report_lines.append("")
    
    # Test set analysis (if available)
    if test_analysis:
        report_lines.append("TEST SET ANALYSIS")
        report_lines.append("-" * 40)
        report_lines.append(f"Total samples: {test_analysis['total_samples']:,}")
        report_lines.append(f"Number of classes: {len(test_analysis['unique_classes'])}")
        report_lines.append(f"Class distribution:")
        
        for class_label, stats in test_analysis['class_stats'].items():
            report_lines.append(f"  Class {class_label}: {stats['count']:,} samples ({stats['percentage']:.2f}%)")
        
        report_lines.append(f"Balance ratio: {test_analysis['balance_ratio']:.3f}")
        report_lines.append(f"Is balanced: {'Yes' if test_analysis['is_balanced'] else 'No'}")
        report_lines.append("")
        
        # Comparison
        report_lines.append("TRAIN VS TEST COMPARISON")
        report_lines.append("-" * 40)
        all_classes = sorted(set(train_analysis['unique_classes']) | set(test_analysis['unique_classes']))
        
        for class_label in all_classes:
            train_pct = train_analysis['class_stats'].get(class_label, {'percentage': 0})['percentage']
            test_pct = test_analysis['class_stats'].get(class_label, {'percentage': 0})['percentage']
            diff = abs(train_pct - test_pct)
            report_lines.append(f"  Class {class_label}: Train {train_pct:.2f}% vs Test {test_pct:.2f}% (diff: {diff:.2f}%)")
        
        report_lines.append("")
    
    # Recommendations
    report_lines.append("RECOMMENDATIONS")
    report_lines.append("-" * 40)
    
    if not train_analysis['is_balanced']:
        report_lines.append("⚠️  IMBALANCED DATASET DETECTED!")
        report_lines.append("Consider the following strategies:")
        report_lines.append("  1. Use class weights in loss function (weights provided above)")
        report_lines.append("  2. Apply oversampling techniques (SMOTE, ADASYN)")
        report_lines.append("  3. Use undersampling for majority class")
        report_lines.append("  4. Apply focal loss or other imbalanced learning techniques")
        report_lines.append("  5. Use stratified sampling for train/validation splits")
    else:
        report_lines.append("✅ Dataset appears to be reasonably balanced")
        report_lines.append("Standard training approaches should work well")
    
    if test_analysis:
        # Check if train and test have similar distributions
        distribution_similar = True
        for class_label in all_classes:
            train_pct = train_analysis['class_stats'].get(class_label, {'percentage': 0})['percentage']
            test_pct = test_analysis['class_stats'].get(class_label, {'percentage': 0})['percentage']
            if abs(train_pct - test_pct) > 10:  # More than 10% difference
                distribution_similar = False
                break
        
        if not distribution_similar:
            report_lines.append("⚠️  Train and test distributions differ significantly!")
            report_lines.append("This may indicate:")
            report_lines.append("  - Data leakage or bias in the split")
            report_lines.append("  - Domain shift between train and test")
            report_lines.append("  - Need for stratified splitting")
        else:
            report_lines.append("✅ Train and test distributions are similar")
    
    report_lines.append("")
    report_lines.append("=" * 80)
    
    report_text = "\n".join(report_lines)
    print(report_text)
    
    if save_report:
        report_path = os.path.join(output_dir, 'class_balance_report.txt')
        with open(report_path, 'w') as f:
            f.write(report_text)
        print(f"\nReport saved to: {report_path}")
    
    return report_text

def main():
    """Main function to run class balance analysis."""
    parser = argparse.ArgumentParser(description='Analyze class balance in failure mode classification dataset')
    parser.add_argument('--train_path', type=str, default='./Data/FD003-train_with_FMlabel.csv',
                        help='Path to training CSV file')
    parser.add_argument('--test_path', type=str, default='./Data/FD003-test_with_FMlabel.csv',
                        help='Path to test CSV file')
    parser.add_argument('--output_dir', type=str, default='./class_balance_analysis',
                        help='Directory to save outputs')
    parser.add_argument('--no_plots', action='store_true',
                        help='Skip generating plots')
    parser.add_argument('--no_report', action='store_true',
                        help='Skip generating text report')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load and analyze data
    print("Starting class balance analysis...")
    data = load_and_analyze_data(args.train_path, args.test_path)
    
    # Analyze training data
    train_analysis = analyze_class_distribution(data['train_df'], "Training Set")
    train_analysis['train_df'] = data['train_df']  # Store for engine analysis
    
    # Analyze test data if available
    test_analysis = None
    if data['test_df'] is not None:
        test_analysis = analyze_class_distribution(data['test_df'], "Test Set")
        test_analysis['test_df'] = data['test_df']  # Store for engine analysis
    
    # Generate visualizations
    if not args.no_plots:
        print("\nGenerating visualizations...")
        create_visualizations(train_analysis, test_analysis, 
                            save_plots=True, output_dir=args.output_dir)
    
    # Generate report
    if not args.no_report:
        print("\nGenerating analysis report...")
        generate_balance_report(train_analysis, test_analysis, 
                              save_report=True, output_dir=args.output_dir)
    
    print(f"\nAnalysis complete! Results saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
