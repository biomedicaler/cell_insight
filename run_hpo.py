import optuna
import logging
import sys
import argparse  # 导入 argparse
from pathlib import Path
from typing import Dict, Any, List
from train_model_hpo import train_single_model


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - [%(levelname)s] - (%(name)s) - %(message)s")
logger = logging.getLogger("HPO_Brain_v2")


def objective(trial: optuna.Trial, hpo_args: argparse.Namespace) -> float:
    """
    Optuna 目标函数 (Trial)。

    Args:
        trial: Optuna 提供的 trial 对象。
        hpo_args: 从 argparse 解析来的“实验配置”。

    Returns:
        float: 这次试验的最终评估指标。
    """

    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])

    def hpo_callback_for_pipeline(epoch: int, metric: float):
        trial.report(metric, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned(f"Trial {trial.number} pruned at epoch {epoch}")

    # 使用 hpo_args 中的路径
    trial_output_dir = hpo_args.output_dir / f"trial_{trial.number}"
    trial_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"--- [Trial {trial.number}/{hpo_args.n_trials}] 开始 ---")
    logger.info(f"  参数: LR={learning_rate:.6f}, BatchSize={batch_size}")

    try:
        # 所有配置都来自 hpo_args
        result = train_single_model(
            model_name=hpo_args.model,
            base_config={},
            output_dir=trial_output_dir,
            data_dir=hpo_args.data_dir,

            force_config=True,

            epochs=hpo_args.epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,

            device=hpo_args.device,
            seed=hpo_args.seed,
            inference_datasets=["val", "test"],

            early_stopping=False,  # 强制禁用常规早停
            patience=20,
            min_delta=0.001,
            monitor_metric=hpo_args.monitor_metric,

            # 注入 HPO 回调
            hpo_callback=hpo_callback_for_pipeline,

            checkpoint_save_dir=trial_output_dir,
            save_frequency=None,
            checkpoint_monitor=None,
        )

        if "error" in result:
            logger.warning(f"Trial {trial.number} 失败: {result['error']}")
            return float("inf") if hpo_args.direction == "minimize" else float("-inf")

        final_metric = result["results"]["early_stopping"]["best_metric"]

        logger.info(f"--- [Trial {trial.number}] 完成 ---")
        logger.info(f"  最终指标 ({hpo_args.monitor_metric}): {final_metric:.6f}")

        return final_metric

    except optuna.TrialPruned as e:
        logger.info(f"--- [Trial {trial.number}] 被剪枝 (Pruned) ---")
        raise
    except Exception as e:
        logger.error(f"--- [Trial {trial.number}] 崩溃 (Crashed) ---", exc_info=True)
        return float("inf") if hpo_args.direction == "minimize" else float("-inf")



def main():
    """
    主函数：解析命令行参数并启动 HPO Study。
    """
    parser = argparse.ArgumentParser(description="HPO (v3 - 自动路径)")

    parser.add_argument("--model", type=str, required=True,
                        help="要优化的模型名称 (例如: unet)")
    parser.add_argument("--data_dir", type=str,
                        default="/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1",
                        help="数据目录")

    parser.add_argument("--base_output_dir", type=Path,
                        default="/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/hpo_runs",
                        help="HPO 运行的 *根* 输出目录 (将自动附加 'model_name_hpo')")

    parser.add_argument("--epochs", type=int, default=100,
                        help="每次试验的最大 Epoch 数")
    parser.add_argument("--seed", type=int, default=1008611,
                        help="全局随机种子")
    parser.add_argument("--device", type=str, default="cuda",
                        help="训练设备 (例如: cuda, cpu)")
    parser.add_argument("--monitor_metric", type=str, default="loss",
                        help="HPO 监控的指标")

    parser.add_argument("--n_trials", type=int, default=100,
                        help="HPO 总试验次数")
    parser.add_argument("--direction", type=str, choices=["minimize", "maximize"],
                        default="minimize", help="优化方向")

    args = parser.parse_args()


    model_hpo_dir = args.base_output_dir / f"{args.model}_hpo"

    args.output_dir = model_hpo_dir

    args.output_dir.mkdir(parents=True, exist_ok=True)

    storage_path = str(args.output_dir / "hpo_study.journal")
    storage = optuna.storages.JournalStorage(
        optuna.storages.JournalFileStorage(storage_path)
    )

    logger.info("创建 Optuna Study...")
    study = optuna.create_study(
        study_name=f"{args.model}_hpo_study",
        storage=storage,
        direction=args.direction,
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=10
        ),
        load_if_exists=True
    )

    logger.info(f"🚀 开始 HPO 优化: {args.model}")
    logger.info(f"   Trials:  {args.n_trials}")
    logger.info(f"   Metric:  {args.monitor_metric} ({args.direction})")

    try:
        # 使用 lambda 函数将 修改后的 "args" 传递给 objective
        study.optimize(
            lambda trial: objective(trial, hpo_args=args),
            n_trials=args.n_trials
        )
    except KeyboardInterrupt:
        logger.warning("\nHPO 被用户手动中断。")

    logger.info("\n" + "=" * 50)
    logger.info("🎉 HPO 完成 🎉")
    logger.info(f"  最佳 Trial 编号: {study.best_trial.number}")
    logger.info(f"  最佳指标值: {study.best_trial.value:.6f}")
    logger.info("  最佳参数 (搜索空间):")
    for key, value in study.best_trial.params.items():
        logger.info(f"    - {key}: {value}")


if __name__ == "__main__":
    main()

    """
    python run_hpo.py --model unet --data_dir  /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1  --base_output_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/inference_results --n_trials 100
    """