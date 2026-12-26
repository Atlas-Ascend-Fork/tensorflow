# LOSS_NOW

## Description

In the  TensorFlow  1.15 training scenario, if the training acceleration function is enabled through the  **experimental_accelerate_train_mode**  or  **accelerate_train_mode**  parameter, you can use this environment variable to set the loss value of the current iteration on the NPU.

- If the session configuration is used in the training script, see the description of the  [experimental_accelerate_train_mode](../tfadapter_1/apiref/session_config/experiment_options.md#experimental_accelerate_train_mode)  parameter.
- If  **NPURunConfig**  is used in the training script, see the description of the [accelerate_train_mode](../tfadapter_1/apiref/npu_config/experimentalconfig_constructor.md) parameter.

The value of this environment variable is of the floating-point type. There is no default value.

## Example

```bash
export LOSS_NOW=7.0
```

## Constraints

This environment variable applies only to the scenario where the  TensorFlow  1.15 network is trained on the Ascend platform.

## Applicability

<!-- npu="960" id1 -->
Ascend 960DT products
<!-- end id1 -->

Ascend 950PR&950DT products

Atlas A3 products

Atlas A2 products

Atlas training products
