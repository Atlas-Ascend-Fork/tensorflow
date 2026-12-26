# set_device_sat_mode

## Description

Sets the process-level overflow/underflow mode for floating-point computation.

- Saturation mode: When overflow occurs during compute, the compute result is saturated as the floating-point extremum \(+-MAX\).
- INF/NaN mode: Complies with IEEE 754 and outputs the INF/NaN compute result based on the definition.

<!-- npu="960" id1 -->
For the  Ascend 960DT products, the overflow/underflow mode can be saturation or Inf/NaN. Retain the default Inf/NaN mode. The saturation mode is used only for compatibility with earlier versions and will not evolve in the future. In addition, the computing accuracy in this mode may be unreliable.
<!-- end id1 -->

For the  Ascend 950PR&950DT products, the overflow/underflow mode can be saturation or Inf/NaN. Retain the default Inf/NaN mode. The saturation mode is used only for compatibility with earlier versions and will not evolve in the future. In addition, the computing accuracy in this mode may be unreliable.

For the  Atlas A3 products, the overflow/underflow mode can be saturation or Inf/NaN. Retain the default Inf/NaN mode. The saturation mode is used only for compatibility with earlier versions and will not evolve in the future. In addition, the computing accuracy in this mode may be unreliable.

For the  Atlas A2 products, the overflow/underflow mode can be saturation or Inf/NaN. Retain the default Inf/NaN mode. The saturation mode is used only for compatibility with earlier versions and will not evolve in the future. In addition, the computing accuracy in this mode may be unreliable.

For the  Atlas training products, the default \(and the only supported\) mode is saturation mode.

## Prototype

```python
def set_device_sat_mode(mode)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| mode | Input | Specified overflow mode.<br><br>  - 0: saturation mode.<br>  - 1: INF/NaN mode. |

  <!-- npu="960" id2 -->
- For the Ascend 960DT products, use the default value 1.
  <!-- end id2 -->
- For the Ascend 950PR&950DT products, use the default value 1.
- For the Atlas A3 products, use the default value 1.
- For the Atlas A2 products, use the default value 1.
- For the Atlas training products, the default (and the only supported) value is 0.

## Returns

None

## Restrictions

This API needs to be configured during running and called before the network script is executed.

## Example

```python
import tensorflow as tf
from npu_bridge.npu_init import *

......
# The following API is called to set the overflow/underflow mode during network execution:
npu_plugin.set_device_sat_mode(1)
sess.run(xxx)

```

Note: For the Atlas training products, you do not need to explicitly call this API.
