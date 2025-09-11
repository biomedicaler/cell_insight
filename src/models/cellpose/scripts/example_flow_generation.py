#!/usr/bin/env python3
"""
流场生成示例脚本
演示如何使用流场生成脚本
"""

import subprocess
import sys
from pathlib import Path


def run_flow_generation():
    """运行流场生成示例"""

    # 示例数据路径（请根据实际情况修改）
    input_dir = "/path/to/your/masks"  # 包含mask文件的目录
    output_dir = "/path/to/output/flows"  # 输出流场的目录

    print("🚀 流场生成示例")
    print("=" * 50)

    # 检查输入目录是否存在
    if not Path(input_dir).exists():
        print(f"❌ 输入目录不存在: {input_dir}")
        print("请修改 input_dir 变量为实际的mask文件目录")
        return

    # 1. 基础版本（单文件处理）
    print("\n📝 1. 基础版本 - 单文件处理")
    print("命令:")
    print(f"python scripts/generate_flows.py {input_dir} {output_dir}")
    print("\n特点:")
    print("- 逐个处理mask文件")
    print("- 内存使用稳定")
    print("- 适合小到中等规模数据")

    # 2. 批处理版本（GPU优化）
    print("\n📝 2. 批处理版本 - GPU优化")
    print("命令:")
    print(
        f"python scripts/generate_flows_batch.py {input_dir} {output_dir} --max-memory-gb 8 --max-workers 4"
    )
    print("\n特点:")
    print("- 批量处理，GPU利用率高")
    print("- 并行I/O和计算")
    print("- 适合大规模数据")

    # 3. 高级选项
    print("\n📝 3. 高级选项")
    print("强制使用CUDA:")
    print(f"python scripts/generate_flows.py {input_dir} {output_dir} --device cuda")
    print("\n自定义迭代次数:")
    print(f"python scripts/generate_flows.py {input_dir} {output_dir} --niter 100")
    print("\n只处理特定格式:")
    print(
        f"python scripts/generate_flows.py {input_dir} {output_dir} --extensions .tif .tiff"
    )
    print("\n预览模式（不实际生成）:")
    print(f"python scripts/generate_flows.py {input_dir} {output_dir} --dry-run")

    # 4. 实际运行示例（如果用户确认）
    print("\n" + "=" * 50)
    print("🤔 是否要运行实际示例？")
    print("注意：这将实际生成流场文件")

    response = input("输入 'yes' 继续，其他任意键退出: ").strip().lower()

    if response == "yes":
        print("\n🚀 开始运行流场生成...")

        # 运行基础版本
        cmd = [
            sys.executable,
            "scripts/generate_flows.py",
            input_dir,
            output_dir,
            "--log-level",
            "INFO",
        ]

        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print("✅ 流场生成完成！")
            print("输出:")
            print(result.stdout)
        except subprocess.CalledProcessError as e:
            print(f"❌ 运行失败: {e}")
            print("错误输出:")
            print(e.stderr)
    else:
        print("👋 示例结束")


def show_help():
    """显示帮助信息"""
    print("📚 流场生成脚本帮助")
    print("=" * 50)

    print("\n🔧 基础版本 (generate_flows.py):")
    print("用途: 逐个处理mask文件，稳定可靠")
    print("适用: 小到中等规模数据")
    print("命令: python scripts/generate_flows.py <input_dir> <output_dir> [选项]")

    print("\n⚡ 批处理版本 (generate_flows_batch.py):")
    print("用途: 批量处理，最大化GPU利用率")
    print("适用: 大规模数据")
    print(
        "命令: python scripts/generate_flows_batch.py <input_dir> <output_dir> [选项]"
    )

    print("\n📋 常用选项:")
    print("--device auto|cuda|mps|cpu    计算设备")
    print("--niter <int>                 扩散迭代次数")
    print("--extensions <list>           支持的文件格式")
    print("--log-level DEBUG|INFO|WARNING|ERROR  日志级别")
    print("--dry-run                     预览模式")
    print("--max-memory-gb <float>       最大GPU内存使用量")
    print("--max-workers <int>           并行线程数")

    print("\n💡 使用建议:")
    print("1. 首次使用建议先运行 --dry-run 预览")
    print("2. 小数据集使用基础版本，大数据集使用批处理版本")
    print("3. 根据GPU内存调整 --max-memory-gb 参数")
    print("4. 使用 --log-level DEBUG 查看详细处理信息")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--help":
        show_help()
    else:
        run_flow_generation()
