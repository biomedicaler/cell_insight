#!/usr/bin/env python3
"""
测试文档生成脚本
从测试代码中提取测试用例信息并生成文档
"""

import os
import sys
import ast
import inspect
from pathlib import Path
from datetime import datetime

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TestDocGenerator:
    """测试文档生成器"""

    def __init__(self, tests_dir="tests"):
        self.tests_dir = Path(tests_dir)
        self.test_files = []
        self.test_cases = []

    def discover_test_files(self):
        """发现测试文件"""
        for file_path in self.tests_dir.glob("test_*.py"):
            if file_path.name != "conftest.py":
                self.test_files.append(file_path)

        print(f"发现 {len(self.test_files)} 个测试文件")

    def extract_test_cases(self, file_path):
        """从测试文件中提取测试用例"""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        try:
            tree = ast.parse(content)
        except SyntaxError as e:
            print(f"语法错误 in {file_path}: {e}")
            return []

        test_cases = []

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                class_name = node.name
                class_doc = ast.get_docstring(node) or ""

                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name.startswith(
                        "test_"
                    ):
                        test_name = item.name
                        test_doc = ast.get_docstring(item) or ""

                        # 提取测试标记
                        decorators = []
                        for decorator in item.decorator_list:
                            if isinstance(decorator, ast.Name):
                                decorators.append(decorator.id)
                            elif isinstance(decorator, ast.Call):
                                if isinstance(decorator.func, ast.Name):
                                    decorators.append(decorator.func.id)

                        test_cases.append(
                            {
                                "file": file_path.name,
                                "class": class_name,
                                "name": test_name,
                                "doc": test_doc,
                                "decorators": decorators,
                                "line": item.lineno,
                            }
                        )

        return test_cases

    def generate_markdown_doc(self, output_file="test_documentation.md"):
        """生成Markdown文档"""
        self.discover_test_files()

        # 提取所有测试用例
        all_test_cases = []
        for file_path in self.test_files:
            test_cases = self.extract_test_cases(file_path)
            all_test_cases.extend(test_cases)

        # 按文件分组
        test_cases_by_file = {}
        for test_case in all_test_cases:
            file_name = test_case["file"]
            if file_name not in test_cases_by_file:
                test_cases_by_file[file_name] = []
            test_cases_by_file[file_name].append(test_case)

        # 生成Markdown内容
        markdown_content = self._generate_markdown_content(test_cases_by_file)

        # 写入文件
        output_path = self.tests_dir / output_file
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)

        print(f"测试文档已生成: {output_path}")
        return output_path

    def _generate_markdown_content(self, test_cases_by_file):
        """生成Markdown内容"""
        content = []

        # 标题和元信息
        content.append("# CellInsight 测试文档")
        content.append("")
        content.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        content.append(f"**测试文件数**: {len(test_cases_by_file)}")
        content.append(
            f"**测试用例数**: {sum(len(cases) for cases in test_cases_by_file.values())}"
        )
        content.append("")

        # 目录
        content.append("## 目录")
        content.append("")
        for file_name in sorted(test_cases_by_file.keys()):
            content.append(f"- [{file_name}](#{file_name.replace('.', '')})")
        content.append("")

        # 测试文件详情
        for file_name in sorted(test_cases_by_file.keys()):
            test_cases = test_cases_by_file[file_name]

            content.append(f"## {file_name}")
            content.append("")

            # 文件统计
            content.append(
                f"**测试类数**: {len(set(case['class'] for case in test_cases))}"
            )
            content.append(f"**测试用例数**: {len(test_cases)}")
            content.append("")

            # 测试用例列表
            content.append("### 测试用例")
            content.append("")

            for test_case in test_cases:
                content.append(f"#### {test_case['name']}")
                content.append("")

                # 基本信息
                content.append(f"- **文件**: `{test_case['file']}`")
                content.append(f"- **类**: `{test_case['class']}`")
                content.append(f"- **行号**: {test_case['line']}")

                if test_case["decorators"]:
                    content.append(
                        f"- **装饰器**: `{', '.join(test_case['decorators'])}`"
                    )

                content.append("")

                # 文档字符串
                if test_case["doc"]:
                    content.append("**描述**:")
                    content.append("")
                    content.append(test_case["doc"])
                    content.append("")

                content.append("---")
                content.append("")

        # 测试统计
        content.append("## 测试统计")
        content.append("")

        # 按类型统计
        test_types = {}
        for test_cases in test_cases_by_file.values():
            for test_case in test_cases:
                file_name = test_case["file"]
                if "core_functionality" in file_name:
                    test_type = "功能测试"
                elif "training_workflow" in file_name:
                    test_type = "训练流程测试"
                elif "inference_workflow" in file_name:
                    test_type = "推理流程测试"
                elif "end_to_end" in file_name:
                    test_type = "端到端测试"
                else:
                    test_type = "其他测试"

                if test_type not in test_types:
                    test_types[test_type] = 0
                test_types[test_type] += 1

        content.append("### 按类型统计")
        content.append("")
        for test_type, count in sorted(test_types.items()):
            content.append(f"- **{test_type}**: {count} 个")
        content.append("")

        # 按装饰器统计
        decorator_stats = {}
        for test_cases in test_cases_by_file.values():
            for test_case in test_cases:
                for decorator in test_case["decorators"]:
                    if decorator not in decorator_stats:
                        decorator_stats[decorator] = 0
                    decorator_stats[decorator] += 1

        if decorator_stats:
            content.append("### 按装饰器统计")
            content.append("")
            for decorator, count in sorted(decorator_stats.items()):
                content.append(f"- **@{decorator}**: {count} 个")
            content.append("")

        # 运行说明
        content.append("## 运行说明")
        content.append("")
        content.append("### 运行所有测试")
        content.append("```bash")
        content.append("python tests/run_tests.py")
        content.append("```")
        content.append("")

        content.append("### 运行特定类型测试")
        content.append("```bash")
        content.append("# 功能测试")
        content.append("python tests/run_tests.py --type functional")
        content.append("")
        content.append("# 训练流程测试")
        content.append("python tests/run_tests.py --type workflow")
        content.append("")
        content.append("# 推理流程测试")
        content.append("python tests/run_tests.py --type inference")
        content.append("")
        content.append("# 端到端测试")
        content.append("python tests/run_tests.py --type e2e")
        content.append("```")
        content.append("")

        content.append("### 使用pytest直接运行")
        content.append("```bash")
        content.append("# 运行所有测试")
        content.append("pytest tests/")
        content.append("")
        content.append("# 运行特定文件")
        content.append("pytest tests/test_core_functionality.py")
        content.append("")
        content.append("# 运行特定测试用例")
        content.append(
            "pytest tests/test_core_functionality.py::TestCoreFunctionality::test_data_loading_functionality"
        )
        content.append("```")
        content.append("")

        return "\n".join(content)


def main():
    """主函数"""
    generator = TestDocGenerator()

    # 生成文档
    output_file = generator.generate_markdown_doc()

    print(f"✅ 测试文档生成完成: {output_file}")

    # 显示统计信息
    generator.discover_test_files()
    all_test_cases = []
    for file_path in generator.test_files:
        test_cases = generator.extract_test_cases(file_path)
        all_test_cases.extend(test_cases)

    print(f"📊 统计信息:")
    print(f"   测试文件: {len(generator.test_files)}")
    print(f"   测试用例: {len(all_test_cases)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
