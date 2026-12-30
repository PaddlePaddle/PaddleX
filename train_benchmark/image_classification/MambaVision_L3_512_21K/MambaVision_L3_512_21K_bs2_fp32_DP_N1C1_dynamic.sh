#!/usr/bin/env bash
export model_item=MambaVision_L3_512_21K
export model_type=dynamic
export batch_size=2
source "$(dirname "${BASH_SOURCE[0]}")/../mambavision_train.inc"
