# RANK_TABLE_FILE

## Description

In TensorFlow distributed training or inference scenarios, this environment variable is used to specify the rank table resource configuration file of the  AI processor  involved in collective communication, including the path and name of the rank table file.

For details about the rank table configuration file, see "Reference \> Cluster Information Configuration" in  [Huawei Collective Communication Library \(HCCL\)](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/930/API/hcclug/hcclug_000001.html).

## Example

```bash
export RANK_TABLE_FILE=/home/test/ranktable.json
```

## Constraints

None

## Applicability

Ascend 950PR&950DT products

Atlas A3 products

Atlas A2 products

Atlas training products

Atlas 300I Duo Inference Card
