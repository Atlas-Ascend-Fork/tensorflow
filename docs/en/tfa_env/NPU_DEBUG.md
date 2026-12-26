# NPU_DEBUG

## Description

Enables or disables debug logging of the TF Adapter in the  TensorFlow  2.6.5 training and online inference scenario.

- **1** or **true**: enabled.
- **0** or **false**: disabled.

## Example

```bash
export NPU_DEBUG=1
```

## Constraints

- This variable should be set before the  **import npu_device**  operation.
- This environment variable applies only to the scenario where the  TensorFlow  2.6.5 network training or online inference is performed on the Ascend platform.

## Applicability

<!-- npu="960" id1 -->
Ascend 960DT products
<!-- end id1 -->

Ascend 950PR&950DT products

Atlas A3 products

Atlas A2 products

Atlas training products

Atlas inference products
