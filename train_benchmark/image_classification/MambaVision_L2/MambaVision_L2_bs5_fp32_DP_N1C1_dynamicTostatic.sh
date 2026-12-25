#!/usr/bin/env bash
export model_item=MambaVision_L2
export model_type=dynamicTostatic
export batch_size=5
source "$(dirname "${BASH_SOURCE[0]}")/../mambavision_train.inc"
