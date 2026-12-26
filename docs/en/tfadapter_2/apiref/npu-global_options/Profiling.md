# Profiling

## profiling_config.enable_profiling

Whether to enable profiling.

- True: enabled. The profiling options are determined by profiling_options.
- False (default): disabled.

Example:

```python
npu.global_options().profiling_config.enable_profiling=True
```

Note: The priority of this configuration item is higher than that of the environment variable [PROFILING_MODE](https://gitcode.com/cann/oam-tools/blob/master/docs/en/user_guide/env-vars/PROFILING_MODE.md).

## profiling_config.profiling_options

Profiling configuration options. For supported options, refer to the environment variable [PROFILING_OPTIONS](https://gitcode.com/cann/oam-tools/blob/master/docs/en/user_guide/env-vars/PROFILING_OPTIONS.md).

Example:

```python
npu.global_options().profiling_config.profiling_options = '{"output":"/tmp/profiling","training_trace":"on","fp_point":"resnet_model/conv2d/Conv2Dresnet_model/batch_normalization/FusedBatchNormV3_Reduce","bp_point":"gradients/AddN_70"}'
```
