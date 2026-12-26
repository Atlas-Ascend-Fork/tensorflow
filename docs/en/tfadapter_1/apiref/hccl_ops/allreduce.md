# allreduce

## Description

Performs the reduction operation on the input data of all ranks in a group and sends the result to the output buffer of all ranks. The reduction operation type is specified by the  **reduction**  parameter. This API operates the collective communication operator AllReduce.

![](../figures/allreduce.png)

## Prototype

```python
def allreduce(tensor, reduction, fusion=1, fusion_id=-1, group="hccl_world_group")
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| tensor | Input | TensorFlow tensor type. The supported data types vary by product. For details, see [Data Type Description](#data-type-description). |
| reduction | Input | Reduction operation, string type. The supported reduction operation types vary by product. For details, see [Reduction Operation Type Description](#reduction-operation-type-description). |
| fusion | Input | AllReduce operator fusion flag, int type. The value can be one of the following:<br><br>  - 0: The AllReduce operator is not fused with other AllReduce operators during network compilation.<br>  - 1: The AllReduce operator is fused based on the gradient splitting policy during network compilation.<br>  - 2: AllReduce operators with the same fusion_id are fused during network compilation. |
| fusion_id | Input | AllReduce operator fusion ID, int type.<br>When fusion is set to 2, AllReduce operators with the same fusion_id are fused during network compilation. |
| group | Input | A string containing a maximum of 128 bytes, including the end character.<br>Group name, which can be a user-defined value or hccl_world_group. |

### Data Type Description

<!-- npu="960" id1 -->
- For the Ascend 960DT products, the supported data types are int8, int16, int32, int64, uint64, float16, float32, float64, and bfp16.
<!-- end id1 -->
- For the Ascend 950PR&950DT products, the supported data types are int8, int16, int32, int64, uint64, float16, float32, float64, and bfp16.
- For the Atlas A3 products, the supported data types are int8, int16, int32, int64, float16, float32, and bfp16.
- For the Atlas A2 products, the supported data types are int8, int16, int32, int64, float16, float32, and bfp16. Note that the performance will deteriorate for the int64 data type.
- For the Atlas training products, the supported data types are int8, int32, int64, float16, and float32.
- For the Atlas 300I Duo inference card, the supported data types are int8, int16, int32, float16, and float32.

### Reduction Operation Type Description

<!-- npu="960" id2 -->
- For the Ascend 960DT products, the supported operation types are sum, max, min, and prod. The prod operation does not support the int16 or bfp16 data type. The performance of the prod operation deteriorates for the float16 data type.
<!-- end id2 -->
- For the Ascend 950PR&950DT products, the supported operation types are sum, max, min, and prod. The prod operation does not support the int16 or bfp16 data type. The performance of the prod operation deteriorates for the float16 data type.
- For the Atlas A3 products, the supported operation types are sum, max, min, and prod. In the current version, the prod operation does not support the int16 or bfp16 data type.
- For the Atlas A2 products, the supported operation types are sum, max, min, and prod. In the current version, the prod operation does not support the int16 or bfp16 data type.
- For the Atlas training products, the supported operation types are sum, prod, max, and min.
- For the Atlas 300I Duo inference card, the supported operation types are sum, max, min, and prod. The max, min, and prod operations do not support the int16 data type.

## Returns

The result tensor after the  **allreduce**  operation is performed on the input tensor.

## Restrictions

- The caller rank must be within the range defined by the  **group**  argument passed to this API call. Otherwise, the API call fails.
- Each rank can have only one input.
- The upstream node of  **allreduce**  must not be  **variable**.
- The input tensor size must be less than or equal to 8 GB.
- For the AllReduce operator fusion, only the reduction type  **sum**  is supported.

## Example

```python
from npu_bridge.hccl import hccl_ops
tensor = tf.random_uniform((1, 3), minval=1, maxval=10, dtype=tf.float32)
result = hccl_ops.allreduce(tensor, "sum")
```
