# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for output path containment against the input directory."""

import importlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOL_ROOT = Path(__file__).resolve().parents[2] / "convert_tf2npu"
sys.path.insert(0, str(TOOL_ROOT))
util = importlib.import_module("util")
util_global = importlib.import_module("util_global")
main = importlib.import_module("main")


def legacy_contains(input_dir, output_dir):
    """Reproduce the old substring-based containment predicate for tests."""
    return (
        str(input_dir).replace("\\", "/") + "/"
        in str(output_dir).replace("\\", "/") + "/"
    )


class OutputPathContainmentTest(unittest.TestCase):
    """Validate output/report path containment checks."""

    def _make_directory_link(self, link, target):
        """Create a directory symlink or Windows junction, skipping if unavailable."""
        if os.name == "nt":
            result = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                capture_output=True,
                check=False,
                text=True,
            )
            if result.returncode != 0:
                self.skipTest(result.stderr or result.stdout)
        else:
            try:
                link.symlink_to(target, target_is_directory=True)
            except (NotImplementedError, OSError) as error:
                self.skipTest(f"directory symlink is unavailable: {error}")

    def test_detects_output_nested_under_input(self):
        """Detect an output directory nested under the input directory."""
        with tempfile.TemporaryDirectory() as temporary:
            input_dir = Path(temporary) / "input"
            input_dir.mkdir()
            output_dir = input_dir / "converted"
            self.assertTrue(util.is_path_within(output_dir, input_dir))

    @unittest.skipIf(os.name == "nt", "path text construction differs on Windows")
    def test_does_not_match_parent_path_by_substring(self):
        """Do not reject a disjoint path merely because it contains the input text."""
        with tempfile.TemporaryDirectory() as temporary:
            input_dir = Path(temporary) / "a" / "b"
            input_dir.mkdir(parents=True)
            rel_input = Path(str(input_dir).lstrip("/"))
            output_dir = Path(temporary) / "x" / rel_input / "out"
            output_dir.parent.mkdir(parents=True)

            self.assertTrue(legacy_contains(input_dir, output_dir))
            self.assertFalse(util.is_path_within(output_dir, input_dir))

    def test_rejects_output_through_junction_from_cli(self):
        """Reject an output path that resolves inside input through a junction."""
        with tempfile.TemporaryDirectory() as temporary:
            input_dir = Path(temporary) / "input"
            input_dir.mkdir()
            output_link = Path(temporary) / "output-link"
            self._make_directory_link(output_link, input_dir)

            util_global.init()
            with self.assertRaises(SystemExit) as error:
                main.para_check_and_set(
                    ["-i", str(input_dir), "-o", str(output_link / "converted")]
                )
            self.assertEqual(error.exception.code, 2)
            self.assertFalse((input_dir / "converted").exists())

    def test_rejects_symlink_parent_component_from_cli(self):
        """Resolve symlinks before applying parent-directory components."""
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            real_dir = base / "a" / "b"
            real_dir.mkdir(parents=True)
            input_dir = base / "a" / "c"
            input_dir.mkdir()
            link = base / "link"
            self._make_directory_link(link, real_dir)

            util_global.init()
            with self.assertRaises(SystemExit) as error:
                main.para_check_and_set(
                    ["-i", str(input_dir), "-o", str(link / ".." / "c")]
                )
            self.assertEqual(error.exception.code, 2)

    def test_rejects_report_junction_before_creating_output_from_cli(self):
        """Reject a report junction before creating the output directory."""
        with tempfile.TemporaryDirectory() as temporary:
            input_dir = Path(temporary) / "input"
            input_dir.mkdir()
            report_link = Path(temporary) / "report-link"
            self._make_directory_link(report_link, input_dir)

            output_dir = Path(temporary) / "output"
            util_global.init()
            with self.assertRaises(SystemExit) as error:
                main.para_check_and_set(
                    [
                        "-i",
                        str(input_dir),
                        "-o",
                        str(output_dir),
                        "-r",
                        str(report_link),
                    ]
                )
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(output_dir.exists())

    def test_rejects_root_input_before_creating_output(self):
        """Reject a root input directory before creating any output."""
        with tempfile.TemporaryDirectory() as temporary:
            root_dir = os.path.abspath(os.sep)
            output_dir = Path(temporary) / "output"
            report_dir = Path(temporary) / "report"

            with self.assertRaises(SystemExit) as error:
                util.check_input_and_output_dir(
                    str(root_dir), str(output_dir), str(report_dir)
                )
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(output_dir.exists())

    @unittest.skipIf(os.name == "nt", "path text construction differs on Windows")
    def test_cli_allows_output_path_that_only_contains_input_text(self):
        """Allow a disjoint output path that only contains the input text."""
        with tempfile.TemporaryDirectory() as temporary:
            input_dir = Path(temporary) / "a" / "b"
            input_dir.mkdir(parents=True)
            rel_input = Path(str(input_dir).lstrip("/"))
            output_dir = Path(temporary) / "x" / rel_input / "out"
            report_dir = Path(temporary) / "report"
            output_dir.parent.mkdir(parents=True)

            self.assertTrue(legacy_contains(input_dir, output_dir))
            util_global.init()
            with patch.object(main, "init_loggers"):
                main.para_check_and_set(
                    ["-i", str(input_dir), "-o", str(output_dir), "-r", str(report_dir)]
                )
            self.assertTrue(output_dir.is_dir())

    def test_rejects_gui_report_junction_through_shared_check(self):
        """Reject a GUI report junction through the shared check."""
        with tempfile.TemporaryDirectory() as temporary:
            input_dir = Path(temporary) / "input"
            input_dir.mkdir()
            report_link = Path(temporary) / "report-link"
            self._make_directory_link(report_link, input_dir)
            output_dir = Path(temporary) / "output"

            with self.assertRaises(SystemExit) as error:
                util.check_input_and_output_dir(
                    str(input_dir), str(output_dir), str(report_link / "report")
                )
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(output_dir.exists())

    @unittest.skipUnless(os.name == "nt", "Windows extended path namespace only")
    def test_windows_extended_path_namespace(self):
        """Treat extended and normal Windows paths for the same directory as equal."""
        with tempfile.TemporaryDirectory() as temporary:
            input_dir = Path(temporary) / "input"
            input_dir.mkdir()
            extended_input = "\\\\?\\" + str(input_dir)
            self.assertTrue(util.is_path_within(extended_input, str(input_dir)))

    def test_allows_sibling_output(self):
        """Allow a sibling output directory."""
        with tempfile.TemporaryDirectory() as temporary:
            input_dir = Path(temporary) / "input"
            output_dir = Path(temporary) / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            self.assertFalse(util.is_path_within(output_dir, input_dir))


if __name__ == "__main__":
    unittest.main()
