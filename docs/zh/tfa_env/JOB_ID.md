# JOB_ID

## 功能描述

TensorFlow训练与在线推理场景下，可通过此环境变量自定义任务ID。

建议配置的字符串中仅包含大小写字母、数字、中划线或下划线，不建议使用以0开头的纯数字作为JOB_ID。

## 配置示例

```bash
export JOB_ID=10087
```

## 使用约束

无

## 支持的型号

<!-- npu="960" id1 -->
Ascend 960DT系列产品
<!-- end id1 -->

Ascend 950PR&950DT系列产品

Atlas A3系列产品

Atlas A2系列产品

Atlas推理系列产品

Atlas训练系列产品
