#!/usr/bin/env bash
export model_item=MambaVision_L3_256_21K
export model_type=dynamicTostatic
export batch_size=2
source "$(dirname "${BASH_SOURCE[0]}")/../mambavision_train.inc"
