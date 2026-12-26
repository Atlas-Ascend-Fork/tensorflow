# send

## Function Description

Sends data to a rank within a collective communication group.

## Function Prototype

```python
def send(tensor, sr_tag, dest_rank, group="hccl_world_group")
```

## Parameters

| Option | Input/Output | Description |
| --- | --- | --- |
| tensor | Input | TensorFlow tensor type. The supported data types vary by product. For details, see [Data Type Description](#data-type-description). |
| sr_tag | Input | Int type.<br>Message tag. The send/recv pairs with the same sr_tag can receive and send data. |
| dest_rank | Input | Int type.<br>Destination rank of the data. This rank indicates the rank ID in the group. |
| group | Input | A string containing a maximum of 128 bytes, including the end character.<br>Group name, which can be a user-defined value or hccl_world_group. |

### Data Type Description

<!-- npu="960" id1 -->
- For the Ascend 960DT products, the supported data types are int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64, and bfp16.
<!-- end id1 -->
- For the Ascend 950PR&950DT products, the supported data types are int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64, and bfp16.
- For the Atlas A3 products, the supported data types are int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64, and bfp16.
- For the Atlas A2 products, the supported data types are int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64, and bfp16.
- For the Atlas training products, the supported data types are int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, and float64.
- For the Atlas 300I Duo inference card, the supported data types are int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, and float64.

## Returns

The result tensor

## Constraints

- The caller rank must be within the range defined by the  **group**  argument passed to this API call. Otherwise, the API call fails.
- The send and receive APIs must be used in pairs. That is, after the send API is called, the next API can be called only after the paired receive API receives data.

## Example

```python
from npu_bridge.hccl import hccl_ops
tensor = tf.random_uniform((1, 3), minval=1, maxval=10, dtype=tf.float32)
sr_tag = 0
dest_rank = 1
result = hccl_ops.send(tensor, sr_tag, dest_rank)
```
