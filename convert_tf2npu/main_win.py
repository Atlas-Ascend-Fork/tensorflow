#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Entry point to initiate script migration on Windows platform"""

import os
import tkinter as tk
from tkinter.filedialog import askopenfilename
from tkinter.filedialog import askdirectory
from tkinter import ttk
import pandas as pd
from tkintertable import TableCanvas  # pylint: disable=import-error
import util_global
from conver import conver
from log import init_loggers
from util import check_input_and_output_dir
from util import resolve_path
import config


def has_distribute_opt():
    """judge if has distribute mode option"""
    return "d" in config.param_config.short_opts


def has_compat_v1_opt():
    """judge if has compat v1 options"""
    return "c" in config.param_config.short_opts


class Analyse:
    """Use Tkinter to display ayalysis result"""

    def __init__(self, parent):
        self.root = parent
        self.root.title(config.TOOL_TITLE)

        self.script_path = tk.StringVar()
        tk.Label(self.root, text="原始脚本路径：").grid(row=0, stick=tk.W)
        tk.Entry(self.root, textvariable=self.script_path, width=30).grid(
            row=0, column=1, padx=10, pady=10
        )
        tk.Button(self.root, text="路径选择", command=self.select_script_path).grid(
            row=0, column=2
        )

        self.output_path = tk.StringVar()
        tk.Label(self.root, text="输出迁移脚本路径：").grid(row=1, stick=tk.W)
        tk.Entry(self.root, textvariable=self.output_path, width=30).grid(
            row=1, column=1, padx=10, pady=10
        )
        tk.Button(self.root, text="路径选择", command=self.select_output_path).grid(
            row=1, column=2
        )

        self.report_path = tk.StringVar()
        tk.Label(self.root, text="输出分析报告路径：").grid(row=2, stick=tk.W)
        tk.Entry(self.root, textvariable=self.report_path, width=30).grid(
            row=2, column=1, padx=10, pady=10
        )
        tk.Button(self.root, text="路径选择", command=self.select_report_path).grid(
            row=2, column=2
        )

        self.main_file = tk.StringVar()
        tk.Label(self.root, text="执行入口脚本：").grid(row=3, stick=tk.W)
        tk.Entry(self.root, textvariable=self.main_file, width=30).grid(
            row=3, column=1, padx=10, pady=10
        )
        tk.Button(self.root, text="文件选择", command=self.select_main_file).grid(
            row=3, column=2
        )

        if has_distribute_opt():
            tk.Label(self.root, text="分布式模式：").grid(row=4, stick=tk.W)
            self.distributed_mode = ttk.Combobox(
                self.root, values=["horovod", "tf_strategy"], width=28
            )
            self.distributed_mode.grid(row=4, column=1, padx=10, pady=10)

        if has_compat_v1_opt():
            tk.Label(self.root, text="迁移后以TF1.X方式运行：").grid(row=5, stick=tk.W)
            self.compat_v1_option = ttk.Combobox(
                self.root, values=["是", "否"], width=28
            )
            self.compat_v1_option.grid(row=5, column=1, padx=10, pady=10)

        tk.Button(self.root, text="开始分析", command=self.analyse).grid(
            row=5, column=2, padx=10, pady=10
        )
        tk.Button(self.root, text="退出", command=exit).grid(
            row=5, column=1, padx=10, pady=10, stick=tk.E
        )

    def hide(self):
        """Do not display root window"""
        self.root.withdraw()

    def show(self):
        """Show updated information to window"""
        self.root.update()
        self.root.deiconify()

    def back_to_main(self, new_frame):
        """Back to root window"""
        new_frame.destroy()
        self.show()

    def select_script_path(self):
        """Select input script directory"""
        path_ = askdirectory()
        self.script_path.set(path_)

    def select_report_path(self):
        """Select report directory"""
        path_ = askdirectory()
        self.report_path.set(path_)

    def select_output_path(self):
        """Select output directory"""
        path_ = askdirectory()
        self.output_path.set(path_)

    def select_main_file(self):
        """Select main file for keras script"""
        main_file_ = askopenfilename()
        self.main_file.set(main_file_)

    def get_output_dir(self):
        """Get selected output directory"""
        output = "output" + util_global.get_value("timestap")
        if self.output_path.get():
            output = self.output_path.get()
        return resolve_path(output)

    def get_main_file(self):
        """Get selected main file"""
        main_file = ""
        if self.main_file.get():
            main_file = self.main_file.get()
            if os.path.isfile(main_file):
                main_file = resolve_path(main_file)
            else:
                raise ValueError("--main args must be existed files")
        return main_file

    def get_report_dir(self):
        """Get selected report directory"""
        report = "report" + util_global.get_value("timestap")
        report_suffix = report
        if self.report_path.get():
            report = self.report_path.get()
            return os.path.join(resolve_path(report), report_suffix)
        return resolve_path(report)

    def get_distributed_mode(self):
        """Get selected distributed mode"""
        distributed_mode = ""
        if self.distributed_mode.get():
            distributed_mode = self.distributed_mode.get()
        return distributed_mode

    def get_compat_v1_option(self):
        """Get compat v1 option"""
        is_compat_v1 = False
        if self.compat_v1_option.get() == "是":
            is_compat_v1 = True
        return is_compat_v1

    def analyse(self):  # pylint: disable=too-many-locals,too-many-statements
        """Initiate API analysis"""
        util_global.init()

        # verify input arguments
        if not self.script_path.get():
            raise ValueError(
                "Parameter error, please select the folder of source script to be converted."
            )
        input_dir = resolve_path(self.script_path.get())

        support_list = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            config.param_config.support_list_filename,
        )

        output = self.get_output_dir()
        report = self.get_report_dir()
        main_file = self.get_main_file()
        distributed_mode = self.get_distributed_mode() if has_distribute_opt() else None
        is_compat_v1 = self.get_compat_v1_option() if has_compat_v1_opt() else False

        input_dir, output, report = check_input_and_output_dir(
            input_dir, output, report
        )
        util_global.set_value("input", input_dir)
        util_global.set_value("list", support_list)
        util_global.set_value("output", output)
        util_global.set_value("report", report)
        util_global.set_value("main", main_file)
        util_global.set_value("distributed_mode", distributed_mode)
        util_global.set_value("is_compat_v1", is_compat_v1)
        init_loggers(report)
        conver()
        self.hide()

        new_frame = tk.Toplevel()
        new_frame.title("Report")

        def handler():
            """Return to the main analysis window."""
            self.back_to_main(new_frame)

        tk.Button(new_frame, text="重新开始分析", command=handler).grid(
            row=6, column=2, padx=10, pady=10, stick=tk.W
        )
        tk.Button(new_frame, text="退出", command=exit).grid(
            row=6, column=1, padx=10, pady=10, stick=tk.E
        )

        # load analysis report
        if self.report_path.get() == "":
            self.report_path.set(os.getcwd())

        report_dir = self.report_path.get()
        lateset = []
        for item in os.listdir(report_dir):
            if "report_npu" in item:
                lateset.append(item)
        lateset.sort()

        report_path = os.path.join(report_dir, lateset[-1], "api_analysis_report.xlsx")
        if not os.path.exists(report_path):
            print("No api analysis report generated.")
            return
        report = pd.read_excel(report_path)
        file_index = report["序号"].values.tolist()
        file_name = report["脚本文件名"].values.tolist()
        code_line = report["代码行"].values.tolist()
        code_module = report["模块名"].values.tolist()
        code_api = report["API名"].values.tolist()
        support_type = report["工具迁移API支持度"].values.tolist()
        migrate_advice = report["说明"].values.tolist()

        table = TableCanvas(new_frame)
        table.show()
        table.addColumn("6")
        table.addColumn("7")
        for i in range(len(file_name) - 10):
            table.addRow()

        for i, name in enumerate(file_name):
            table.model.setValueAt(file_index[i], i, 0)
            table.model.setValueAt(name, i, 1)
            table.model.setValueAt(code_line[i], i, 2)
            table.model.setValueAt(code_module[i], i, 3)
            table.model.setValueAt(code_api[i], i, 4)
            table.model.setValueAt(support_type[i], i, 5)
            table.model.setValueAt(migrate_advice[i], i, 6)

        table.model.columnlabels["1"] = "序号"
        table.model.columnlabels["2"] = "脚本文件名"
        table.model.columnlabels["3"] = "代码行"
        table.model.columnlabels["4"] = "模块名"
        table.model.columnlabels["5"] = "API名"
        table.model.columnlabels["6"] = "工具迁移API支持度"
        table.model.columnlabels["7"] = "说明"

        table.show()


if __name__ == "__main__":
    root = tk.Tk()
    if has_compat_v1_opt():
        root.geometry("460x300")
    else:
        root.geometry("430x220")
    app = Analyse(root)
    root.mainloop()
