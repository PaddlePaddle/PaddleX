#!/usr/bin/env bash
export model_item=MambaVision_L2_512_21K
export model_type=dynamicTostatic
export batch_size=2
source "$(dirname "${BASH_SOURCE[0]}")/../mambavision_train.inc"
