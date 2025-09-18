#!/usr/bin/env python3
"""
测试运行脚本
提供便捷的测试运行选项
"""
import sys
import subprocess
import argparse
from pathlib import Path


def run_command(cmd, description):
    """运行命令并显示结果"""
    print(f"\n{'='*60}")
    print(f"运行: {description}")
    print(f"命令: {' '.join(cmd)}")
    print('='*60)
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.stdout:
        print("输出:")
        print(result.stdout)
    
    if result.stderr:
        print("错误:")
        print(result.stderr)
    
    if result.returncode != 0:
        print(f"❌ {description} 失败 (退出码: {result.returncode})")
        return False
    else:
        print(f"✅ {description} 成功")
        return True


def main():
    parser = argparse.ArgumentParser(description="运行 Celllnsight 测试套件")
    parser.add_argument("--type", choices=["unit", "integration", "performance", "all"], 
                       default="all", help="测试类型")
    parser.add_argument("--coverage", action="store_true", help="生成覆盖率报告")
    parser.add_argument("--parallel", action="store_true", help="并行运行测试")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细输出")
    parser.add_argument("--file", help="运行特定测试文件")
    parser.add_argument("--class", dest="test_class", help="运行特定测试类")
    parser.add_argument("--method", help="运行特定测试方法")
    parser.add_argument("--skip-slow", action="store_true", help="跳过慢速测试")
    parser.add_argument("--skip-gpu", action="store_true", help="跳过GPU测试")
    
    args = parser.parse_args()
    
    # 构建 pytest 命令
    cmd = ["python", "-m", "pytest"]
    
    # 添加测试路径
    if args.file:
        cmd.append(f"tests/{args.file}")
    else:
        cmd.append("tests/")
    
    # 添加测试类型过滤
    if args.type == "unit":
        cmd.extend(["-k", "not integration and not performance"])
    elif args.type == "integration":
        cmd.extend(["-k", "integration"])
    elif args.type == "performance":
        cmd.extend(["-k", "performance"])
    
    # 添加其他选项
    if args.verbose:
        cmd.append("-v")
    
    if args.parallel:
        cmd.extend(["-n", "auto"])
    
    if args.coverage:
        cmd.extend(["--cov=src", "--cov-report=html", "--cov-report=term-missing"])
    
    if args.skip_slow:
        cmd.extend(["-m", "not slow"])
    
    if args.skip_gpu:
        cmd.extend(["-m", "not gpu"])
    
    if args.test_class:
        cmd.extend(["-k", args.test_class])
    
    if args.method:
        cmd.extend(["-k", args.method])
    
    # 运行测试
    success = run_command(cmd, f"运行 {args.type} 测试")
    
    if success:
        print(f"\n🎉 所有测试通过!")
        if args.coverage:
            print("📊 覆盖率报告已生成: htmlcov/index.html")
    else:
        print(f"\n❌ 测试失败!")
        sys.exit(1)


if __name__ == "__main__":
    main()
