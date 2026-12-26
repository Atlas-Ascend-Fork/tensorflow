# ASCEND_DEVICE_ID

## Description

Specifies the logical ID of the AI processor used by the current process.

The value range is \[0, N – 1\] and the default value is 0. N indicates the number of devices on the physical machine, VM, or in a container.

Use cases:

The TensorFlow framework network performs training or online inference on the Ascend platform.

## Example

```bash
export ASCEND_DEVICE_ID=0
```

## Constraints

None

## Applicability

<!-- npu="960" id1 -->
Ascend 960DT products
<!-- end id1 -->

Ascend 950PR&950DT products

Atlas A3 products

Atlas A2 products

Atlas inference products

Atlas training products
