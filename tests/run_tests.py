#!/usr/bin/env python3
"""
测试运行脚本
提供便捷的测试执行接口
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
from datetime import datetime

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def run_tests(
    test_type="all", verbose=True, coverage=True, parallel=False, timeout=300
):
    """运行测试"""

    # 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 构建pytest命令
    cmd = [sys.executable, "-m", "pytest"]

    # 添加测试路径
    if test_type == "all":
        cmd.append("tests/")
    elif test_type == "functional":
        cmd.append("tests/test_core_functionality.py")
    elif test_type == "workflow":
        cmd.append("tests/test_training_workflow.py")
    elif test_type == "inference":
        cmd.append("tests/test_inference_workflow.py")
    elif test_type == "e2e":
        cmd.append("tests/test_end_to_end.py")
    else:
        cmd.append(f"tests/{test_type}")

    # 添加选项
    if verbose:
        cmd.append("-v")

    # 创建报告目录
    reports_dir = project_root / "reports"
    os.makedirs(reports_dir, exist_ok=True)

    # 生成报告文件名（带时间戳）
    html_report = reports_dir / f"test_report_{timestamp}.html"
    json_report = reports_dir / f"test_report_{timestamp}.json"
    coverage_html_dir = reports_dir / f"coverage_html_{timestamp}"

    # 添加HTML报告（如果可用）
    try:
        import pytest_html

        cmd.extend([f"--html={html_report}", "--self-contained-html"])
    except ImportError:
        print("⚠️  pytest-html未安装，跳过HTML报告")

    # 添加JSON报告（如果可用）
    try:
        import pytest_jsonreport  # noqa: F401

        cmd.extend(["--json-report", f"--json-report-file={json_report}"])
    except ImportError:
        print("⚠️  pytest-json-report未安装，跳过JSON报告")
        json_report = None

    # 添加覆盖率（如果可用）
    if coverage:
        try:
            import pytest_cov

            cmd.extend(
                [
                    "--cov=src",
                    f"--cov-report=html:{coverage_html_dir}",
                    "--cov-report=term-missing",
                ]
            )
        except ImportError:
            print("⚠️  pytest-cov未安装，跳过覆盖率报告")

    # 添加并行（如果可用）
    if parallel:
        try:
            import pytest_xdist

            cmd.extend(["-n", "auto"])
        except ImportError:
            print("⚠️  pytest-xdist未安装，跳过并行测试")

    # 添加超时（如果可用）
    if timeout:
        try:
            import pytest_timeout

            cmd.extend(["--timeout", str(timeout)])
        except ImportError:
            print("⚠️  pytest-timeout未安装，跳过超时设置")

    # 添加其他基本选项
    cmd.extend(["--tb=short", "--durations=10"])

    print(f"执行测试命令: {' '.join(cmd)}")
    print(f"工作目录: {project_root}")
    print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 执行测试
    try:
        result = subprocess.run(cmd, cwd=str(project_root))
        return result.returncode, timestamp, html_report, json_report, coverage_html_dir
    except KeyboardInterrupt:
        print("\n测试被用户中断")
        return 1, timestamp, html_report, json_report, coverage_html_dir
    except Exception as e:
        print(f"测试执行失败: {e}")
        return 1, timestamp, html_report, json_report, coverage_html_dir


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="运行CellInsight测试")

    parser.add_argument(
        "--type",
        choices=["all", "functional", "workflow", "inference", "e2e"],
        default="all",
        help="测试类型",
    )

    parser.add_argument("--no-verbose", action="store_true", help="禁用详细输出")

    parser.add_argument("--no-coverage", action="store_true", help="禁用覆盖率报告")

    parser.add_argument("--parallel", action="store_true", help="并行运行测试")

    parser.add_argument("--timeout", type=int, default=300, help="测试超时时间（秒）")

    args = parser.parse_args()

    # 运行测试
    return_code, timestamp, html_report, json_report, coverage_html_dir = run_tests(
        test_type=args.type,
        verbose=not args.no_verbose,
        coverage=not args.no_coverage,
        parallel=args.parallel,
        timeout=args.timeout,
    )

    if return_code == 0:
        print("\n🎉 所有测试通过！")
        print("📊 测试报告已生成:")

        # 检查并显示HTML报告
        if os.path.exists(html_report):
            print(f"   - HTML报告: {html_report}")

        # 检查并显示JSON报告
        if json_report and os.path.exists(json_report):
            print(f"   - JSON报告: {json_report}")

        # 检查并显示覆盖率报告
        if os.path.exists(coverage_html_dir):
            print(f"   - 覆盖率报告: {coverage_html_dir}/index.html")
    else:
        print(f"\n💥 测试失败，返回码: {return_code}")
        print("📊 部分测试报告可能已生成:")

        # 检查并显示HTML报告
        if os.path.exists(html_report):
            print(f"   - HTML报告: {html_report}")

        # 检查并显示JSON报告
        if json_report and os.path.exists(json_report):
            print(f"   - JSON报告: {json_report}")

    return return_code


if __name__ == "__main__":
    sys.exit(main())
